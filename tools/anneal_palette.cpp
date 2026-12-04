// Simulated annealing of a tiny image on a weighted sum of box scores at several radii.
// in: raw floats h*w*3 Oklab (L 0..100) and an opaque mask. usage: anneal in.bin w h moves T0 T1 seed out.bin r:weight ...
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
int main(int argc,char**argv){
    FILE*f=fopen(argv[1],"rb"); int w=atoi(argv[2]),h=atoi(argv[3]),n=w*h; long moves=atol(argv[4]); double T0=atof(argv[5]),T1=atof(argv[6]); std::mt19937_64 rng(atol(argv[7]));
    std::vector<float> v(n*3); std::vector<unsigned char> m(n); if(fread(v.data(),4,n*3,f)!=size_t(n*3)||fread(m.data(),1,n,f)!=size_t(n)) return 1; fclose(f);
    int R=argc-9; std::vector<int> rad(R); std::vector<double> wt(R); for(int k=0;k<R;k++) sscanf(argv[9+k],"%d:%lf",&rad[k],&wt[k]);
    std::vector<int> id; std::vector<int> id_of; for(int p=0;p<n;p++) if(m[p]) id.push_back(p); int N=id.size();
    std::uniform_int_distribution<int> pick(0,N-1); std::uniform_real_distribution<double> u(0,1);
    for(int a=N-1;a>0;a--){int b=rng()%(a+1); for(int c=0;c<3;c++) std::swap(v[id[a]*3+c],v[id[b]*3+c]);}
    auto in=[&](int p,int q,int r){return std::abs(p%w-q%w)<=r && std::abs(p/w-q/w)<=r;};
    std::vector<std::vector<unsigned char>> W(R,std::vector<unsigned char>(n*n)); std::vector<double> S(R*n*3,0),E(R*n,0),cnt(R*n,0);
    for(int k=0;k<R;k++) for(int p=0;p<n;p++) for(int q=0;q<n;q++){W[k][p*n+q]=in(p,q,rad[k]); if(W[k][p*n+q]&&m[q]){cnt[k*n+p]++; for(int c=0;c<3;c++) S[(k*n+p)*3+c]+=v[q*3+c];}}
    auto err=[&](int k,int p,const float*x,const double*s){double e=0; for(int c=0;c<3;c++){double d=x[c]-s[c]/cnt[k*n+p]; e+=d*d;} return e;};
    double total=0; for(int k=0;k<R;k++) for(int p:id){E[k*n+p]=err(k,p,&v[p*3],&S[(k*n+p)*3]); total+=wt[k]*E[k*n+p]/N;}
    double best=total; std::vector<float> bv=v; std::vector<double> ne(R*n); std::vector<int> touched; touched.reserve(R*n);
    for(long t=0;t<moves;t++){
        double T=T0*std::pow(T1/T0,double(t)/moves);
        int i=id[pick(rng)],j=id[pick(rng)]; if(i==j) continue;
        float d[3]={v[j*3]-v[i*3],v[j*3+1]-v[i*3+1],v[j*3+2]-v[i*3+2]};
        double delta=0; touched.clear();
        for(int k=0;k<R;k++) for(int p:id){
            int mm=int(W[k][p*n+i])-int(W[k][p*n+j]); if(!mm&&p!=i&&p!=j) continue;
            const float*x=&v[(p==i?j:p==j?i:p)*3]; double s[3]; for(int c=0;c<3;c++) s[c]=S[(k*n+p)*3+c]+mm*d[c];
            double e=err(k,p,x,s); ne[k*n+p]=e; delta+=wt[k]*(e-E[k*n+p])/N; touched.push_back(k*n+p);
        }
        if(delta<0 || u(rng)<std::exp(-delta/T)){
            for(int k=0;k<R;k++) for(int p:id){int mm=int(W[k][p*n+i])-int(W[k][p*n+j]); if(mm) for(int c=0;c<3;c++) S[(k*n+p)*3+c]+=mm*d[c];}
            for(int t2:touched) E[t2]=ne[t2];
            for(int c=0;c<3;c++) std::swap(v[i*3+c],v[j*3+c]);
            total+=delta; if(total<best-1e-9){best=total; bv=v;}
        }
    }
    printf("%.5f\n",best); f=fopen(argv[8],"wb"); fwrite(bv.data(),4,n*3,f); fclose(f);
}
