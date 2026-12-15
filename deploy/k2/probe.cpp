#include <algorithm>
// One local reference producer inside the team's stream implementation.
// There is deliberately no network listener and no external pose input.
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <csignal>
#include <mutex>
#include <sys/file.h>
#include <unistd.h>

namespace probe {
using Clock = std::chrono::steady_clock;

int64_t now() { timespec t{}; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1000000000LL + t.tv_nsec; }
struct PD {
    double ref, q, dq, p, d, raw, signed_limited, limit;
    bool valid;
};
using Both = std::array<PD,12>;
Both current{};
void pd(bool left, int i, double ref, double q, double dq, double kp, double kd,
        double scale, double raw) {
    current[(left?0:6)+i]={ref,q,dq,scale*kp*(ref-q),-scale*kd*dq,raw,0,0,true};
}
void limit(bool left, int i, double out, double cap) {
    auto &v=current[(left?0:6)+i]; v.signed_limited=out; v.limit=cap;
}
volatile sig_atomic_t interrupted=0;
void cancel(int sig) { interrupted=sig; }
double smooth(double x) {
    x=std::clamp(x,0.,1.);
    return x*x*x*(10+x*(-15+6*x));
}
// 1 s settle, 2 s initialization, 1 s hold, 2 s excursion, 1 s hold,
// 2 s return to test start, 2 s return to measured pose, 1 s settle.
double offset(int alias,double sec) {
    double init=smooth((sec-1)/2)-smooth((sec-9)/2);
    double test=smooth((sec-4)/2)-smooth((sec-7)/2);
    if(alias==52 || alias==72) return .2*init+.6*test; // knee rod mm
    if(alias==10 || alias==30) return -.25*init-.75*test; // shoulder deg
    return 0;
}
} // namespace probe

#pragma pack(push)
#define main original_stream_main
#include "stream.inc"
#undef main
#include "observation_imu.h"
#pragma pack(pop)
using namespace motor_dojo_v2;

// Observe the existing domain check, including incomplete working counters.
// startCycle invokes the callback on the very same thread after each exchange.
static int64_t good_bus_ns=0;
static bool complete=false;
extern "C" void __real_ecrt_domain_state(const ec_domain_t*,ec_domain_state_t*);
extern "C" void __wrap_ecrt_domain_state(const ec_domain_t *d,ec_domain_state_t *s) {
    __real_ecrt_domain_state(d,s);
    complete=s->wc_state==EC_WC_COMPLETE && s->working_counter>0;
    if(complete) good_bus_ns=probe::now();
}

namespace probe {
constexpr int samples=2400;
constexpr int width=30;
using Pose=std::array<double,width>;
struct Sensor { ObservationImu imu{}; int64_t read_ns=0; };
struct Row {
    int64_t t=0, bus=0, done=0;
    Sensor sensor{};
    Pose measured{}, reference{}, target{}, velocity{}, effort{}, command{}, status{}, error{};
    Both leg{};
};
static std::array<Row,samples> logrows;
static Sensor latest;
static std::mutex imu_lock;

// The vendor shared-memory reader can wait on a semaphore. Never wait for
// it in the drive cycle or on the shutdown path.
void observe() {
    try {
        ObservationImuReader reader;
        if(!reader.connect()) return;
        while(true) {
            Sensor s{reader.readLatest(),now()};
            { std::lock_guard<std::mutex> lock(imu_lock); latest=s; }
            std::this_thread::sleep_for(std::chrono::milliseconds(4));
        }
    } catch(...) {}
}

struct Trial {
    bool legs,arms,monitor;
    BodyRegistration body=resolveBodyGroups({"head","waist","left_arm","right_arm","left_leg","right_leg"});
    EthercatMaster master;
    RuckigStreamController planner{.005,3};
    MotionPlanConfig plan;
    CommandState cmd;
    Pose base{},prev{},reference{};
    enum Phase { Warmup, Enabling, Sampling, Stopping } phase=Warmup;
    int64_t start=0,stable=0,last=0,previous_bus=0,stop_time=0;
    int count=0,off_count=0,cycle=0;
    bool enabled=false,off=false;
    const char* reason="startup";
    int fault_alias=0;
    explicit Trial(std::string stage):legs(stage=="lower"||stage=="mixed"),
            arms(stage=="upper"||stage=="mixed"),monitor(stage=="inspect") {
        body.enable_motor_aliases.clear();
        for(int a:body.motor_aliases)
            if((legs && a>=50 && a<=75) || (arms && (a==10 || a==30)))
                body.enable_motor_aliases.push_back(a);
        g_control_motor_aliases=&body.enable_motor_aliases;
        g_control_hand_aliases=&body.enable_hand_aliases;
        auto &cfg=g_leg_cst_pd_cfg;
        cfg.active=cfg.enabled=legs;
        cfg.pd_space=LegCstPdSpace::Joint;
        cfg.effort_scale=.5;
        cfg.raw_abs_limit.fill(80);
        cfg.force_latch=false;
        cfg.dq_pd_max=40;
        cfg.dq_warn_lin=10; cfg.dq_cut_lin=20;
        cfg.dq_warn_rot=20; cfg.dq_cut_rot=40;
        cfg.timeout_ms=100;
        cfg.log_tau=false; // record every cycle in RAM, not /tmp symlinks
        plan.use_ruckig=true; plan.speed=3; plan.step_ms=5;
        plan.overspeed_mode=MotionPlanConfig::OverspeedMode::Stop;
        cmd.stream_mode.store(true); cmd.speed=3;
    }
    bool selected(int a) const {return aliasInVec(a,body.enable_motor_aliases);}
    bool valid(int a,double q) {
        auto *m=getMotorByAlias(a);
        return m && std::isfinite(q) && q>=m->min_pos && q<=m->max_pos;
    }
    // Check both coupled ankles and both knees in the existing MotorApi
    // convention. Do not import the visualization swap. Limits: Body30 MJCF.
    bool inside(const Pose &r) const {
        if (arms && (std::abs(r[4])>90 || std::abs(r[11])>90)) return false;
        if (!legs) return true;
        constexpr double lo[]={-.175,-1.047,-1.513,0,-1.047,-.436};
        constexpr double hi[]={1.047,1.047,.399,2.138,.349,.436};
        for(int side=0;side<2;side++){
            std::array<double,6> rods{};
            std::copy_n(r.begin()+18+6*side,6,rods.begin());
            auto q=convertLegPoseR5ToJoint(rods,side==0,false,LegJointConvention::MotorApi);
            for(int j=0;j<6;j++) if(!std::isfinite(q[j]) || q[j]<lo[j] || q[j]>hi[j])return false;
            double roll=side?-q[5]:q[5];
            if(std::abs(detail::ankleL1(q[4],roll)-rods[4])>.1 ||
               std::abs(detail::ankleL2(q[4],roll)-rods[5])>.1) return false;
        }
        return true;
    }
    bool healthy(int a) {
        return isJointFeedbackValid(master,a) && master.getErrorCode(a)==0
            && !(master.getStatusWord(a)&8) && valid(a,readJointPosR5(master,a));
    }
    void stop(const char* cause,int a=0) {
        if(phase==Stopping) return;
        reason=cause; fault_alias=a; phase=Stopping; stop_time=now();
        if(enabled) {
            deactivateLegCstHostPd(master,kLeftLegAliases,kRightLegAliases,g_leg_cst_pd_rt);
            syncTargetsFromActual(master,body.enable_motor_aliases);
            enableBodyDevices(master,body,false);
        } else master.stop();
    }
    void check_off(int64_t t) {
        bool clear=complete;
        for(int a:body.enable_motor_aliases){
            unsigned sw=master.getStatusWord(a);
            const auto state=sw&0x6f;
            clear=clear && (state==0x21 || state==0x23 || (sw&0x4f)==0x40)
                && master.getErrorCode(a)==0 && master.getEnableRequested(a)==0;
        }
        off_count=clear ? off_count+1:0;
        if(t-stop_time>=500000000 && off_count>=20) {off=true; master.stop();}
        else if(t-stop_time>=1500000000) master.stop();
    }
    void step(int64_t t) {
        Row &r=logrows[count];
        r.t=t; r.bus=good_bus_ns;
        if(imu_lock.try_lock()){r.sensor=latest;imu_lock.unlock();}
        if(count && (t-last>10000000 || t-last<2000000)) return stop("servo_period");
        const double dt=count?(t-last)*1e-9:.005;
        last=t;
        for(int i=0;i<width;i++) {
            int a=body.motor_aliases[i];
            double q=readJointPosR5(master,a);
            r.measured[i]=q;
            r.velocity[i]=master.getVelocityActual(a);
            r.effort[i]=master.getTorqueActual(a);
            r.status[i]=master.getStatusWord(a); r.error[i]=master.getErrorCode(a);
            if(!count) base[i]=prev[i]=q;
            r.reference[i]=base[i]+(selected(a)?offset(a,(count/4)*.02):0);
            if(selected(a)){
                if(!valid(a,r.reference[i])) return stop("reference_range",a);
                const bool linear=getMotorByAlias(a)->type==MotorType::LINEAR;
                if(std::abs(q-prev[i])>(linear?20.:40.)*dt) return stop("speed",a);
                if(std::abs(q-r.reference[i])>(linear?3.:2.)) return stop("tracking",a);
                JointFreezeOffender err;
                if(checkJointViolation(a,r.reference[i],count?reference[i]:q,3,.005,err))
                    return stop("slew",a);
            }
            prev[i]=q;
        }
        if(!inside(r.measured)||!inside(r.reference))return stop("joint_range_or_ankle_IK");
        if(interrupted) return stop("signal");
        // Order is exactly the registered semantic order checked before init.
        if(count%4==0) {
            reference=r.reference;
            if(arms) {
                cmd.left_arm_valid=cmd.right_arm_valid=true;
                for(int j=0;j<7;j++){
                    cmd.left_arm[j]=reference[4+j]; cmd.right_arm[j]=reference[11+j];
                }
                onTcpMotionTargetsUpdated(master,cmd,plan,&planner);
            }
            cmd.last_leg_tcp_stamp=Clock::now();
        }
        if(arms) stepStreamMotion(master,cmd,plan,&planner);
        if(legs) {
            current={};
            executeLegCstHostPdStep(master,kLeftLegAliases,kRightLegAliases,
                true,reference.data()+18,true,reference.data()+24,true,
                cmd.last_leg_tcp_stamp,.005,g_leg_cst_pd_cfg,g_leg_cst_pd_rt);
            r.leg=current;
            for(int j=0;j<12;j++){
                auto &side=j<6?g_leg_cst_pd_rt.left:g_leg_cst_pd_rt.right;
                r.command[18+j]=side[j%6].cmd_tau;
                if(!current[j].valid || !std::isfinite(current[j].raw) ||
                    std::abs(r.command[18+j])>80) return stop("invalid_PD",body.motor_aliases[18+j]);
            }
        }
        for(int i=0;i<width;i++) {
            int a=body.motor_aliases[i];
            r.target[i]=readTargetPositionR5(master,a);
            if(selected(a)&&!valid(a,r.target[i]))return stop("target_range",a);
        }
        r.done=now();
        if(++count==(monitor?400:samples)) stop("complete");
    }
    void tick() {
        const int64_t t=now();
        if(phase==Stopping) return check_off(t);
        if(interrupted) return stop("signal");
        if(phase==Warmup) {
            if(t-start>60000000000LL) return stop("warmup_timeout");
            if(!complete) {stable=0;return;}
            for(int a:body.enable_motor_aliases){
                if(!isJointFeedbackValid(master,a)) {stable=0;return;}
                if(!healthy(a)) return stop("pre_enable_feedback",a);
                if(master.getStatusWord(a)&4) return stop("already_enabled",a);
            }
            if(!stable)stable=t;
            if(t-stable<500000000) return;
            if(monitor){phase=Sampling;previous_bus=t;return;}
            // Refuse a clipped initialization before requesting any enable.
            for(int a:body.enable_motor_aliases) {
                double q=readJointPosR5(master,a);
                if(!valid(a,q+offset(a,6))) return stop("no_travel",a);
            }
            Pose initial{},peak{};
            for(int i=0;i<width;i++){
                int a=body.motor_aliases[i];
                initial[i]=readJointPosR5(master,a);
                peak[i]=initial[i]+offset(a,6);
            }
            if(!inside(initial)||!inside(peak))return stop("pre_enable_joint_range");
            syncTargetsFromActual(master,body.enable_motor_aliases);
            if(interrupted) return stop("signal");
            master.setMonitorMode(false);
            enabled=true; enableBodyDevices(master,body,true);
            phase=Enabling; start=t; stable=0; previous_bus=t;
            return;
        }
        if(!complete || t-good_bus_ns>5000000 || t-previous_bus>5000000)
            return stop("bus_timeout");
        previous_bus=t;
        bool ready=true;
        for(int a:body.enable_motor_aliases){
            if(!healthy(a)) return stop("drive_fault",a);
            if((master.getStatusWord(a)&0x6f)==7)return stop("quick_stop",a);
            if(!master.isOperationEnabled(a) || (master.getStatusWord(a)&0x6f)!=0x27) {
                if(phase==Sampling) return stop("lost_enable",a);
                ready=false;
            }
        }
        if(phase==Enabling){
            if(t-start>5000000000LL) return stop("enable_timeout");
            if(!ready){stable=0;return;}
            if(!stable) stable=t;
            if(t-stable<500000000) return;
            syncTargetsFromActual(master,body.enable_motor_aliases);
            phase=Sampling;
        }
        if(cycle++%5==0) step(t);
    }
    int run() {
        const std::vector<int> order{7,8,90,91,10,11,12,13,14,15,16,30,31,32,33,34,35,36,
                                     50,51,53,52,54,55,70,71,73,72,74,75};
        if(body.motor_aliases!=order || body.enable_motor_aliases.size()!=
           static_cast<size_t>((legs?12:0)+(arms?2:0))) return 2;
        master.setMonitorMode(true);
        if(!master.init(0) || !initBodyDevices(master,body) || !master.activate()) {
            master.shutdown(); return 3;
        }
        start=now();
        master.startCycle(1000,[this]() {
            try { tick(); }
            catch(...) { stop("exception"); }
        });
        for(int a:body.motor_aliases)
            std::printf("final alias=%d selected=%d sw=0x%04x error=0x%04x\n",
                        a,selected(a),master.getStatusWord(a),master.getErrorCode(a));
        master.shutdown();
        return (!enabled||off) && std::string(reason)=="complete"?0:4;
    }
    bool save(FILE* f, const char* stage,int rc) {
#ifdef K2_TRANSPORT_TEST
        const char* source="transport_test";
#else
        const char* source="k2_owner";
#endif
        std::fprintf(f,"{\"schema\":\"k2-stream-1\",\"source\":\"%s\",\"stage\":\"%s\",\"reason\":\"%s\","
            "\"fault_alias\":%d,\"signal\":%d,\"enabled\":%s,\"disabled_confirmed\":%s,"
            "\"samples\":%d,\"rc\":%d,\"support\":\"suspended\",\"policy_action\":null,"
            "\"pd_space\":\"joint\",\"effort_scale\":0.5,\"limit_nm\":130,\"raw_cap\":80,"
            "\"kp\":[150,400,200,300,60,60],\"kd\":[30,30,15,30,10,10],"
            "\"dq_alpha\":0.25,\"ruckig_speed\":3,\"hz\":200,\"ref_hz\":50,"
            "\"clock\":\"steady_ns\",\"motors\": [",source,stage,reason,fault_alias,
            int(interrupted),enabled?"true":"false",off?"true":"false",count,rc);
        for(int i=0;i<width;i++){
            auto *m=getMotorByAlias(body.motor_aliases[i]);
            std::fprintf(f,"%s[%d,\"%s\",\"%s\",%d]",i?",":"",m->alias,
                         m->name.c_str(),m->unit.c_str(),selected(m->alias));
        }
        std::fprintf(f,"]}\n");
        for(int i=0;i<count;i++) {
            auto &r=logrows[i];
            std::fprintf(f,"{\"tick\":%d,\"t\":%lld,\"bus\":%lld,\"done\":%lld,\"imu\":",
                    i,(long long)r.t,(long long)r.bus,(long long)r.done);
            auto &imu=r.sensor.imu;
            if(imu.valid){
                std::fprintf(f,"[%lld",(long long)r.sensor.read_ns);
                for(auto v:{imu.rpy,imu.gyro,imu.acc})
                    for(int k=0;k<3;k++)
                        if(std::isfinite(v[k]))std::fprintf(f,",%.9g",v[k]);else std::fprintf(f,",null");
                std::fprintf(f,"]");
            } else std::fprintf(f,"null");
            auto emit=[&](const char* name,const Pose &arr){
                std::fprintf(f,",\"%s\":[",name);
                for(int k=0;k<width;k++) std::fprintf(f,"%s%.12g",k?",":"",arr[k]);
                std::fprintf(f,"]");
            };
            emit("ref",r.reference); emit("r5",r.measured); emit("pdo",r.target);
            emit("vel_raw",r.velocity); emit("tau_raw",r.effort);
            emit("sw",r.status); emit("error",r.error);
            if(legs){
                std::fprintf(f,",\"leg_cmd_raw\":[");
                for(int j=0;j<12;j++) std::fprintf(f,"%s%.0f",j?",":"",r.command[18+j]);
                std::fprintf(f,"],\"leg_pd\":[");
                for(int j=0;j<12;j++){
                    auto &v=r.leg[j];
                    std::fprintf(f,"%s[%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g]",
                        j?",":"",v.ref,v.q,v.dq,v.p,v.d,v.raw,v.signed_limited,v.limit);
                }
                std::fprintf(f,"]");
            }
            std::fprintf(f,"}\n");
        }
        return !std::ferror(f) && std::fflush(f)==0 && fsync(fileno(f))==0;
    }
};
} // namespace probe

#ifndef K2_TRANSPORT_TEST
int main(int argc,char** argv) {
    using namespace probe;
    if(argc!=3 || geteuid()!=0 || !isatty(STDIN_FILENO)) return 2;
    std::string stage=argv[1];
    if(stage!="upper" && stage!="lower" && stage!="mixed" && stage!="inspect") return 2;
    if(std::string(argv[2])!=(stage=="inspect"?"--monitor":"--site-confirmed"))return 2;
    const int fd=open("/run/lock/supersonic-k2.lock",O_CREAT|O_NOFOLLOW|O_RDWR,0600);
    if(fd<0 || flock(fd,LOCK_EX|LOCK_NB)!=0)return 3;
    for(int sig:{SIGINT,SIGTERM,SIGHUP,SIGQUIT})std::signal(sig,cancel);
    FILE* f=std::fopen("capture.jsonl.partial","wx");
    if(!f)return 3;
    if (const char *owner=std::getenv("SUDO_UID")) {
        if(fchown(fileno(f),std::stoul(owner),-1)!=0) return 3;
    }
    std::thread(observe).detach();
    Trial trial(stage);
    int rc=trial.run();
    if(!trial.save(f,argv[1],rc) || std::fclose(f)!=0 ||
       (!rc && std::rename("capture.jsonl.partial","capture.jsonl")!=0)) rc=5;
    std::printf("STOP reason=%s signal=%d samples=%d enabled=%d disabled_confirmed=%d rc=%d\n",
                trial.reason,int(interrupted),trial.count,trial.enabled,trial.off,rc);
    std::fflush(nullptr);
    std::_Exit(rc); // no wait on an external IMU semaphore
}
#endif
