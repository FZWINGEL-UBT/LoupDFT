#pragma once
#include <cmath>
#include "core/types.hpp"
namespace ldft::molecular {
// Short-range uniform-gas exchange attenuation.
LDFT_HD inline void sr_normal(double y, double& e, double& d_y) {
  const double t0 = (1.0/(y));
  const double t1 = (y*y);
  const double t2 = (1.0/(t1));
  const double t3 = 2.0 - t2;
  const double t4 = exp(-t1);
  const double t5 = 1.0 - t4;
  const double t6 = t3*t5 + 1.0;
  const double t7 = -t0*t6 + 3.5449077018110321*erf(y);
  e = -2.0/3.0*t0*t7 + 1.0;
  d_y = (4.0/3.0)*t0*((1.0/2.0)*t0*t7 + t0*(t3*t4*y + t5/(y*y*y)) - 1.0/2.0*t2*t6 - 2.0*t4);
}
// Low-density expansion of the same attenuation.
LDFT_HD inline void sr_small(double y, double& e, double& d_y) {
  const double t0 = (y*y);
  const double t1 = 351982350720.0*t0;
  const double t2 = (y*y*y*y);
  const double t3 = pow(y, 6.0);
  const double t4 = pow(y, 8.0);
  const double t5 = pow(y, 10.0);
  const double t6 = pow(y, 12.0);
  const double t7 = pow(y, 14.0);
  const double t8 = pow(y, 16.0);
  const double t9 = pow(y, 18.0);
  e = (1.0/21118941043200.0)*t0*(-t1 + 50283192960.0*t2 - 6518191680.0*t3 + 761866560.0*t4 - 80582040.0*t5 + 7759752.0*t6 - 684684.0*t7 + 55692.0*t8 - 4199.0*t9 + 2346549004800.0);
  d_y = (1.0/5279735260800.0)*y*(-t1 + 75424789440.0*t2 - 13036383360.0*t3 + 1904666400.0*t4 - 241746120.0*t5 + 27159132.0*t6 - 2738736.0*t7 + 250614.0*t8 - 20995.0*t9 + 1173274502400.0);
}
// Semilocal energy per volume and partial derivatives.
LDFT_HD inline void wb97m_core(double rho, double sigma, double tau, double atten, double& e, double& d_rho, double& d_sigma, double& d_tau, double& d_atten) {
  const double t0 = 1.5874010519681995;
  const double t1 = pow(rho, -8.0/3.0);
  const double t2 = sigma*t1;
  const double t3 = t0*t2;
  const double t4 = 0.004*t3 + 1.0;
  const double t5 = (1.0/(t4));
  const double t6 = pow(rho, 5.0/3.0);
  const double t7 = 2.0800838230519041;
  const double t8 = 4.60115111447049;
  const double t9 = t7*t8;
  const double t10 = t6*t9;
  const double t11 = 10.0*tau;
  const double t12 = 3.0*t10;
  const double t13 = t11 + t12;
  const double t14 = (1.0/(t13));
  const double t15 = 0.68278406325529568;
  const double t16 = 1.4422495703074084*t15;
  const double t17 = t16*(t14*(0.777*t10 - 2.59*tau) + 0.004028*t3*t5 + 0.85);
  const double t18 = atten*t17;
  const double t19 = pow(rho, 4.0/3.0);
  const double t20 = (3.0/4.0)*t19;
  const double t21 = t0/pow(rho, 32.0/3.0);
  const double t22 = 0.2*t3 + 1.0;
  const double t23 = (sigma*sigma*sigma*sigma)/(t22*t22*t22*t22);
  const double t24 = t14*(13.605*t10 - 45.35*tau);
  const double t25 = -t11 + t12;
  const double t26 = (t25*t25);
  const double t27 = (1.0/(t13*t13));
  const double t28 = t26*t27;
  const double t29 = pow(rho, -8.0);
  const double t30 = (t25*t25*t25*t25);
  const double t31 = (1.0/(t13*t13*t13*t13));
  const double t32 = t30*t31;
  const double t33 = t29*t32;
  const double t34 = (1.0/(t22*t22*t22));
  const double t35 = (sigma*sigma*sigma)*t34;
  const double t36 = t33*t35;
  const double t37 = 0.0091968*t21*t23 + t24 + 3.39*t28 - 0.136896*t36 - 0.443;
  const double t38 = cbrt(rho);
  const double t39 = (1.0/(t38));
  const double t40 = t0*t16;
  const double t41 = t39*t40;
  const double t42 = 0.003194258518*t41 + 0.0310907;
  const double t43 = 2.4494897427831781;
  const double t44 = 0.56418958354775629;
  const double t45 = t44/sqrt(rho);
  const double t46 = pow(rho, 2.0/3.0);
  const double t47 = (1.0/(t46));
  const double t48 = 1.2599210498948732;
  const double t49 = 0.46619407703541161;
  const double t50 = t48*t49*t7;
  const double t51 = 1.7817974362806786;
  const double t52 = 0.99234319760992796;
  const double t53 = t52/pow(rho, 1.0/6.0);
  const double t54 = 0.096345415695*t41 + 0.05232875717*t43*t45 + 0.0097184864595*t47*t50 + 0.219483242115*t51*t53;
  const double t55 = 1.0 + (1.0/(t54));
  const double t56 = log(t55);
  const double t57 = t42*t56;
  const double t58 = 1.8171205928321397*t15;
  const double t59 = t39*t58;
  const double t60 = 0.00664408259*t59 + 0.0621814;
  const double t61 = 1.7320508075688773;
  const double t62 = 3.3019272488946267;
  const double t63 = t49*t62;
  const double t64 = 0.23615562999*t0*t53 + 0.05093278474*t45*t61 + 0.007662924829*t47*t63 + 0.11154099532*t59;
  const double t65 = 1.0 + (1.0/(t64));
  const double t66 = log(t65);
  const double t67 = t57 - t60*t66;
  const double t68 = t14*(4.074*t10 - 13.58*tau);
  const double t69 = pow(t25, 6.0);
  const double t70 = t69/pow(t13, 6.0);
  const double t71 = 0.006*t3 + 1.0;
  const double t72 = (1.0/(t71));
  const double t73 = t3*t72;
  const double t74 = t28*t73;
  const double t75 = t70*t73;
  const double t76 = 2.924*t28 + t68 - 1.39*t70 - 0.052872*t74 + 0.054852*t75 + 1.0;
  const double t77 = t37*t57 + t67*t76;
  const double t78 = (1.0/(t19));
  const double t79 = t40*t78;
  const double t80 = 0.0010647528393333333*t56*t79;
  const double t81 = t44/pow(rho, 3.0/2.0);
  const double t82 = (1.0/(t6));
  const double t83 = t52/pow(rho, 7.0/6.0);
  const double t84 = t42*(0.026164378585*t43*t81 + 0.006478990973*t50*t82 + 0.0365805403525*t51*t83 + 0.032115138565*t79)/((t54*t54)*t55);
  const double t85 = t0*t23/pow(rho, 35.0/3.0);
  const double t86 = t46*t9;
  const double t87 = t14*t86;
  const double t88 = t25*t27*t86;
  const double t89 = (1.0/(t13*t13*t13));
  const double t90 = (t25*t25*t25)*t35;
  const double t91 = 2.73792*t9/pow(rho, 22.0/3.0);
  const double t92 = pow(t13, -5.0);
  const double t93 = t58*t78;
  const double t94 = t14*t25;
  const double t95 = pow(t25, 5.0)*t92;
  const double t96 = 41.7*t86;
  const double t97 = sigma*t0/pow(rho, 11.0/3.0);
  const double t98 = t72*t97;
  const double t99 = t14*t26;
  const double t100 = t69*t92;
  const double t101 = sigma*t62*t8/(rho*rho);
  const double t102 = 0.52872*t101;
  const double t103 = (sigma*sigma);
  const double t104 = t103*t48;
  const double t105 = t104/pow(rho, 19.0/3.0);
  const double t106 = t105/(t71*t71);
  const double t107 = 1.64556*t101*t72;
  const double t108 = atten*t16;
  const double t109 = sigma*t21/t22;
  const double t110 = t2*t72;
  const double t111 = 2.0*t14;
  e = rho*t77 - t18*t20;
  d_rho = rho*(t14*t67*(0.001755264*t100*t106 - 0.146272*t100*t98 + t102*t28*t72 - t102*t72*t94 - 0.001691904*t106*t99 - t107*t70 + t107*t95 - 29.24*t28*t86 + t70*t96 + 22.45*t86*t94 + 6.79*t86 - t95*t96 + 0.140992*t98*t99) - t37*t80 + t37*t84 + t57*(-33.9*t26*t86*t89 + t30*t35*t91*t92 - t31*t90*t91 - 0.2190336*t32*t85 - 0.0980992*t85 + 22.675*t87 + 11.225*t88 + 1.095168*t32*t35/pow(rho, 9.0) + 0.03923968*pow(sigma, 5.0)*t48/(pow(rho, 43.0/3.0)*pow(t22, 5.0))) + t76*(-t60*(0.039359271665*t0*t83 + 0.02546639237*t61*t81 + 0.0051086165526666667*t63*t82 + 0.037180331773333333*t93)/((t64*t64)*t65) + 0.0022146941966666667*t66*t93 - t80 + t84)) + t108*t20*(-8.5930666666666667e-5*t105/(t4*t4) + 0.010741333333333333*t5*t97 - 1.295*t87 + 1.295*t88) - t18*t38 + t77;
  d_sigma = -3.0/4.0*atten*t5*t93*(-3.2224e-5*t2*t5 + 0.004028*t48) + rho*(t1*t26*t27*t48*t67*t72*(-0.000658224*t110*t32 + 0.000634464*t110 + 0.054852*t32*t48 - 0.052872*t48) - t103*t34*t57*(-0.0821376*t109*t32 - 0.0367872*t109 + 0.410688*t33 + 0.01471488*t104/(pow(rho, 40.0/3.0)*(t22*t22))));
  d_tau = t14*(10.0*rho*(t57*(t111*(-10.17*t10 + 33.9*tau) - t24 - 6.78*t28 + 0.547584*t29*t89*t90 + 0.547584*t36 - 4.535) - t67*(-t111*(-8.772*t10 + 29.24*tau) - 0.105744*t14*t25*t73 + 5.848*t28 + t68 - 8.34*t70 + 0.329112*t73*t95 - 0.105744*t74 + 0.329112*t75 - 8.34*t95 + 1.358)) + 1.9425*t108*t19*(t94 + 1.0));
  d_atten = -t17*t20;
}

LDFT_HD inline void wb97m(double rho,double sigma,double tau,double& e,double& vrho,double& vsigma,double& vtau) {
  if (rho < 1e-14) { e=vrho=vsigma=vtau=0.; return; }
  double y=cbrt(29.608813203268074*rho)/0.3, atten, slope, d_atten;
  if(y<0.6) sr_small(y,atten,slope);
  else sr_normal(y,atten,slope);
  wb97m_core(rho,sigma,tau,atten,e,vrho,vsigma,vtau,d_atten);
  vrho+=d_atten*slope*y/(3*rho);
}
}
