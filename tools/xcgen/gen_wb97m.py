"""Generate closed-shell semilocal ωB97M for molecular D3(BJ) calculations."""
from pathlib import Path
import sympy as s
from gen_xc import emit, ex_lda, kf, pw_g, rs_of, PW_MOD, F, R

def generate():
    n, sigma, tau, atten, y = s.symbols("rho sigma tau atten y", positive=True)
    x2 = sigma/4/(n/2)**R(8,3)
    def u(g):
        return g*x2/(1+g*x2)
    uniform = R(3,10)*n*kf(n)**2
    w = (uniform-tau)/(uniform+tau)
    ux, us, uo = (u(F(g)) for g in (".004",".2",".006"))
    gx = F(".85") + F("1.007")*ux + F(".259")*w
    gs = F(".443")-F("1.437")*us**4-F("4.535")*w-F("3.39")*w**2+F("4.278")*w**4*us**3
    go = 1+F("1.358")*w+F("2.924")*w**2-F("8.812")*w**2*uo-F("1.39")*w**6+F("9.142")*w**6*uo
    parallel=pw_g(rs_of(n/2),*PW_MOD["p1"])
    total=pw_g(rs_of(n),*PW_MOD["p0"])
    e=ex_lda(n)*gx*atten+n*(parallel*gs+(total-parallel)*go)
    core=emit("wb97m_core",[n,sigma,tau,atten],e,"Semilocal energy per volume and partial derivatives.")
    a=1/(2*y)
    delta=s.exp(-y**2)-1
    exact=1-8*a/3*(s.sqrt(s.pi)*s.erf(y)+2*a*((1-2*a**2)*delta-R(1,2)))
    small=s.series(exact,y,0,22).removeO()
    code = "#pragma once\n#include <cmath>\n#include \"core/types.hpp\"\nnamespace ldft::molecular {\n"
    code += emit("sr_normal",[y],exact,"Short-range uniform-gas exchange attenuation.")
    code += emit("sr_small",[y],small,"Low-density expansion of the same attenuation.")
    code += core
    code += """
LDFT_HD inline void wb97m(double rho,double sigma,double tau,double& e,double& vrho,double& vsigma,double& vtau) {
  if (rho < 1e-14) { e=vrho=vsigma=vtau=0.; return; }
  double y=cbrt(29.608813203268074*rho)/0.3, atten, slope, d_atten;
  if(y<0.6) sr_small(y,atten,slope);
  else sr_normal(y,atten,slope);
  wb97m_core(rho,sigma,tau,atten,e,vrho,vsigma,vtau,d_atten);
  vrho+=d_atten*slope*y/(3*rho);
}
}
"""
    return code

if __name__=="__main__":
    (Path(__file__).resolve().parents[2]/"src/operators/molecular_wb97m.hpp").write_text(generate())
