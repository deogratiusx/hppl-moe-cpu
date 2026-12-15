#include <initializer_list>
#include "avx2.cpp"
#include <cstdio>
#include <cstring>
#include <cmath>
int main(){
for(int k: {16,64,704,2816}) for(int b=1;b<=8;++b){
  float w[2816*9],x[2816*8],a[72],y[72]; uint16_t v[2816*9];
  for(int j=0;j<9*k;++j){ w[j]=(j%17-8)*0.0625f; std::memcpy(v+j,(char*)(w+j)+2,2); }
  for(int j=0;j<b*k;++j) x[j]=(j%13-6)*0.125f;
  if(fused(v,x,y,9,k,b)||separate(w,x,a,9,k,b))return 1;
  for(int j=0;j<9*b;++j){float ref=0;for(int i=0;i<k;++i) ref+=w[(j%9)*k+i]*x[(j/9)*k+i]; if(a[j]!=ref||y[j]!=ref)return 2;}
}
puts("32 x86 pairs OK");
}
