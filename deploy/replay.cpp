// Reads prevalidated simulation fixtures from stdin. No SDK, network or hardware.
#include "servo.hpp"
#include <iostream>
#include <stdexcept>
using namespace supersonic;
static Body read_body() {
    Body b;
    for (double &x:b) if (!(std::cin>>x)) throw std::runtime_error("bad input");
    return b;
}
int main() {
    std::uint64_t n=0;
    if (!(std::cin>>n) || n==0) return 1;
    Gains g{read_body(),read_body(),read_body(),read_body(),read_body(),read_body(),read_body(),read_body(),read_body()};
    Servo servo(g, Stage::full);
    double peak=0;
    for (std::uint64_t i=0;i<n;++i) {
        Input x{i,i*5000000,i/4,(i/4)*20000000,read_body(),read_body(),read_body(),true};
        auto expected=read_body();
        auto p=servo.inspect(x,x.sample_ns);
        if (!p || p->writable) return 2;
        for (int j=0;j<30;++j) peak=std::max(peak,std::abs(expected[j]-p->limited[j]));
        if (!i) {
            Servo gap(g,Stage::upper), stale(g,Stage::lower), invalid(g,Stage::full);
            if (!gap.inspect(x,0) || gap.inspect(x,0) || stale.inspect(x,5000000)) return 3;
            x.valid=false;
            if (invalid.inspect(x,0)) return 4;
            x.valid=true;
            if (invalid.inspect(x,0) || stale.inspect(x,0)) return 5;
        }
    }
    std::cout<<"ticks="<<n<<" max_abs_Nm="<<peak<<" fault_latch=ok writable=false\n";
    return peak>1e-7;
}
