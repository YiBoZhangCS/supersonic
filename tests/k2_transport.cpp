// Offline link test. No EtherCAT library or shared memory, no device nodes.
// Compile against the same generated includes and Ruckig as the real owner.
#define K2_TRANSPORT_TEST
#include "../deploy/k2/probe.cpp"
#include <cassert>

namespace {
int64_t tick_ns=1000000000;
int cycle_index;
std::string fault;
struct Motor {bool enabled=false;int mode=8,torque=0,pos=0,target=0;};
Motor motors[100]{};
int writes;
}
extern "C" int __wrap_clock_gettime(clockid_t, timespec* t){
    t->tv_sec=tick_ns/1000000000; t->tv_nsec=tick_ns%1000000000; return 0;
}
namespace motor_dojo_v2 {
double EthercatMaster::getFingerPositionDeg(int,int){std::abort();}
int16_t EthercatMaster::getFingerTorqueActual(int,int){std::abort();}
void EthercatMaster::setFingerMode(int,int,int8_t){std::abort();}
void EthercatMaster::setFingerTorque(int,int,int16_t){std::abort();}
bool EthercatMaster::init(int){return true;}
bool EthercatMaster::activate(){return true;}
void EthercatMaster::shutdown(){}
bool EthercatMaster::addMotorSlave(uint16_t a,uint16_t){
    double q=0;
    if(!(std::cin>>q)) std::abort();
    motors[a].pos=convertR5PositionToRaw(q,*lookupR5JointParams(a));
    return true;
}
bool EthercatMaster::addDexterousHandSlave(uint16_t,uint16_t){std::abort();}
void EthercatMaster::enableAllFingers(int){std::abort();}
void EthercatMaster::disableAllFingers(int){std::abort();}
void EthercatMaster::setEnable(int a,uint8_t en){
    if(!en){assert(motors[a].torque==0);assert(motors[a].mode==8);}
    motors[a].enabled=en;
}
uint8_t EthercatMaster::getEnableRequested(int a)const{return motors[a].enabled;}
bool EthercatMaster::isOperationEnabled(int a)const{return motors[a].enabled;}
uint16_t EthercatMaster::getStatusWord(int a){
    return (motors[a].enabled || (fault=="stuck" && cycle_index>2000))?0x27:0x23;
}
int32_t EthercatMaster::getPositionActual(int a){return motors[a].pos;}
int32_t EthercatMaster::getTargetPosition(int a){return motors[a].target;}
double EthercatMaster::getPositionActualDeg(int){std::abort();}
double EthercatMaster::getTargetPositionDeg(int){std::abort();}
void EthercatMaster::setTargetPositionDeg(int,double){std::abort();}
void EthercatMaster::setTargetPosition(int a,int32_t x){motors[a].target=x;}
void EthercatMaster::setOperationMode(int a,int8_t m){motors[a].mode=m;}
void EthercatMaster::setTargetTorque(int a,int16_t t){
    assert(a>=50&&a<=75);assert(std::abs(t)<=80);
    if(t!=0)assert(motors[a].enabled && motors[a].mode==10);
    motors[a].torque=t;writes++;
}
int16_t EthercatMaster::getTorqueActual(int){return 0;}
int32_t EthercatMaster::getVelocityActual(int){return 0;}
uint16_t EthercatMaster::getErrorCode(int a){return fault=="error" && a==52 ? 0x7320:0;}
void EthercatMaster::startCycle(uint32_t rate,std::function<void()> callback){
    assert(rate==1000);running_=true;
    for(cycle_index=0;running_ && cycle_index<20000;++cycle_index){
        tick_ns+=1000000;
        complete=!(cycle_index==7001 && fault=="timeout");
        if(complete)good_bus_ns=tick_ns;
        if(cycle_index==7001 && (fault=="signal"||fault=="stuck"))std::raise(SIGINT);
        callback();
    }
    assert(!running_);
}
}
int main(int argc,char **argv){
    assert(argc==3);
    fault=argv[2];
    std::signal(SIGINT,probe::cancel);
    probe::Trial trial(argv[1]);
    // Reconstruct only the first R5 measurement of a previous owner log.
    // It is the only record where a zero-initialized velocity filter is plausible.
    if(fault=="first-row") {
        assert(trial.legs && !trial.arms);
        double reference[12];
        for(int i=0;i<12;i++){
            int a=trial.body.motor_aliases[18+i];
            double actual;
            assert(std::cin>>reference[i]>>actual);
            motors[a].pos=convertR5PositionToRaw(actual,*lookupR5JointParams(a));
            motors[a].enabled=true;
        }
        executeLegCstHostPdStep(trial.master,kLeftLegAliases,kRightLegAliases,
            true,reference,true,reference+6,true,probe::Clock::now(),.005,
            g_leg_cst_pd_cfg,g_leg_cst_pd_rt);
        for(int a:trial.body.enable_motor_aliases)std::cerr<<motors[a].torque<<" ";
        std::cerr<<"\n";
        return 0;
    }
    int rc=trial.run();
    if(fault=="error"){assert(!trial.enabled && !writes);assert(rc);return 0;}
    if(trial.monitor){assert(!writes&&!trial.enabled);}
    else {assert(trial.off==(fault!="stuck"));assert((writes>0)==trial.legs);}
    for(auto&m:motors)assert(!m.enabled && !m.torque && m.mode==8);
    if(fault=="none")assert(rc==0);
    else {
        assert(rc!=0 && trial.count>0 && trial.count<probe::samples);
        assert(std::string(trial.reason)==(fault=="timeout"?"bus_timeout":"signal"));
    }
    fprintf(stderr,"test %s %s n=%d reason=%s off=%d\n",argv[1],argv[2],trial.count,trial.reason,trial.off);
    if(fault=="none" || fault=="signal"){
        FILE*f=fopen(fault=="none"?"test-only.jsonl":"capture.jsonl.partial","w");
        assert(trial.save(f,argv[1],rc));fclose(f);
    }
}
