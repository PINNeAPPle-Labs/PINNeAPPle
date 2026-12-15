"""As equações do catálogo em LaTeX: o que cada referência resolve, na forma em que se lê e se confere.

Fica num módulo e não espalhado pelas classes porque é a única parte do catálogo que é *texto matemático*: o relatório
renderiza cada linha com o mathtext do matplotlib, e uma equação que não compila aparece como erro na hora de gerar o
PDF, não meses depois quando alguém tenta ler. ``tests/test_lpm_catalogue.py`` renderiza todas.

A notação é a de um livro: ``\\frac`` para razão, ``\\partial`` para derivada, ``\\sum`` e ``\\int`` com limites,
``\\mathrm`` para nomes (``Re``, ``Fo``, ``sup``). Nada de símbolos unicode colados — a fonte matemática do gráfico
não tem o glifo e o leitor recebe um quadrado.
"""
from __future__ import annotations

#: family name -> one LaTeX expression per line (no ``$``: quem renderiza envolve)
EQUATIONS: dict[str, tuple[str, ...]] = {
    "pp_fin": (r"q=\frac{T_{\mathrm{fin}}-T_\infty}{R_{\mathrm{tot}}},\quad R=\frac{1}{hA\eta},\quad "
               r"\eta=\frac{\tanh mL}{mL},\quad m=\sqrt{\frac{hP}{kA}}",),
    "pp_airfoil": (r"C_p=1-\left(\frac{V}{U}\right)^2,\quad \Gamma=-4\pi aU\sin(\alpha+\beta)",),
    "pp_nozzle": (r"\frac{p}{p_0}=\left(1+\frac{\gamma-1}{2}M^2\right)^{-\frac{\gamma}{\gamma-1}}",),
    "pp_exchanger": (r"\varepsilon=f\left(\mathrm{NTU},C_r\right),\quad \mathrm{NTU}=\frac{UA}{C_{\min}},\quad "
                     r"\frac{1}{UA}=\frac{1}{h_iA_i}+\frac{1}{h_oA_o}",),
    "pp_bracket": (r"\mathbf{K}\mathbf{u}=\mathbf{f},\quad "
                   r"\sigma_{vm}=\sqrt{\sigma_1^2-\sigma_1\sigma_2+\sigma_2^2}",),
    "pp_airfoil_rans": (r"C_p=\frac{2p}{\rho U^2}",),
    "pp_airfoil_cfd": (r"\nabla\cdot\mathbf{u}=0,\quad \mathbf{u}\cdot\nabla\mathbf{u}=-\nabla p+\nabla\cdot\left["
                       r"\left(\nu+\nu_t\right)\left(\nabla\mathbf{u}+\nabla\mathbf{u}^{T}\right)\right],\quad "
                       r"C_p=\frac{p-p_\infty}{\frac{1}{2}\rho U^2}",),
    "pp_wing3d": (r"\mathbf{A}\,\Gamma=\mathbf{b}(\alpha),\quad "
                  r"C_p=\frac{C_{p,\mathrm{sec}}\left(c_l\right)}{\sqrt{1-M^2}}",),
    "pp_nozzle3d": (r"\frac{p}{p_0}=\left(1+\frac{\gamma-1}{2}M^2\right)^{-\frac{\gamma}{\gamma-1}},\quad "
                    r"\frac{\dot m\sqrt{T_0}}{p_0A_t}=\sqrt{\frac{\gamma}{R}}\,M"
                    r"\left(1+\frac{\gamma-1}{2}M^2\right)^{-\frac{\gamma+1}{2(\gamma-1)}}",),
    "pp_fin3d": (r"\nabla\cdot\left(k\nabla T\right)=0,\quad "
                 r"-k\frac{\partial T}{\partial n}=h\left(T-T_\infty\right)",),
    "pp_exchanger3d": (r"\nabla\cdot\left(k\nabla T\right)=0,\quad -k\frac{\partial T}{\partial n}="
                       r"h_t\left(T-T_h\right)+h_s\left(T-T_c\right)",),
    "pp_bracket3d": (r"\nabla\cdot\sigma=0,\quad \sigma=\mathbf{D}:\varepsilon,\quad "
                     r"\left.\mathbf{u}\right|_{\Gamma_D}=0",),
    "pp_car": (r"C_p=\frac{p-p_\infty}{\frac{1}{2}\rho U^2}",),
    "pp_motor": (r"B_n(\theta)=B_{\mathrm{sat}}\tanh\left(\frac{\mu_0\left[F_m(\theta)+F_a\cos p\theta\right]}"
                 r"{g\,B_{\mathrm{sat}}}\right),\quad F_m=\frac{B_r t_m}{\mu_0\mu_r}",),
    "pp_coldplate": (r"T-T_{\mathrm{in}}=\frac{\dot q\,x}{\dot m c_p}+\frac{q}{hA}+\frac{q''t}{k}+"
                     r"\frac{q''\left(L_f^2-d^2\right)}{2kt}",),
    "pp_turbine": (r"a=\frac{1}{\frac{4F\sin^2\varphi}{\sigma C_n}+1},\quad "
                   r"a'=\frac{1}{\frac{4F\sin\varphi\cos\varphi}{\sigma C_t}-1}",),
    "pp_aircraft": (r"\mathbf{A}\,\Gamma=\mathbf{b}(\alpha),\quad "
                    r"C_p=\frac{C_{p,\mathrm{sec}}\left(c_l\right)}{\sqrt{1-M^2}}",),
    "pp_pipeflow": (r"\Delta p=\left(f\frac{L}{D}+\sum K\right)\frac{1}{2}\rho V^2,\quad "
                    r"\frac{1}{\sqrt{f}}=-2\log_{10}\left(\frac{\varepsilon}{3.7D}+\frac{2.51}{\mathrm{Re}\sqrt{f}}\right)",),
    "pp_pipeerosion": (r"E=K\,\dot m_p\,U^{2.6}\frac{F(\theta)}{A},\quad "
                       r"F(\theta)=0.55\sin^2\theta\left(1+0.6\left(1-\cos\theta\right)\right)",),
    "pp_reservoir": (r"p(r)=p_e-\frac{q\mu}{2\pi kh}\ln\frac{r_e}{r}",),
    "pp_billet": (r"T(r,t)=T_s+2\left(T_0-T_s\right)\sum_{n=1}^{\infty}"
                  r"\frac{e^{-\beta_n^2\mathrm{Fo}}\,J_0\left(\beta_n r/R\right)}{\beta_n J_1\left(\beta_n\right)},\quad "
                  r"J_0\left(\beta_n\right)=0",),
    "pp_furnace": (r"q''=\frac{\Delta T}{\frac{1}{h_i}+\sum_j\frac{t_j}{k_j}+\frac{1}{h_o}}",),
    "pp_windfarm": (r"U(x)=U_\infty\sqrt{1-\sum_i\left(\frac{2}{3}\left(\frac{D/2}{D/2+kx_i}\right)^2\right)^2}",),
    "pp_antenna": (r"E(\theta)\propto\frac{\cos\left(\frac{\pi L}{\lambda}\cos\theta\right)}{\sin\theta}"
                   r"\left|\frac{\sin\left(N\psi/2\right)}{N\sin\left(\psi/2\right)}\right|,\quad "
                   r"\psi=\frac{2\pi d}{\lambda}\cos\theta+\delta",),
    "pp_waveguide": (r"E_y=E_0\sin\frac{\pi x}{a},\quad f_c=\frac{c}{2a},\quad "
                     r"\lambda_g=\frac{\lambda}{\sqrt{1-\left(f_c/f\right)^2}}",),
    "pp_capacitor": (r"\nabla^2V=0,\quad V=V_0\ \mathrm{e}\ 0\ \mathrm{nas\ placas},\quad \mathbf{E}=-\nabla V",),
    "pp_cantilever": (r"\sigma(x,y)=\frac{M(x)\,y}{I},\quad M(x)=P(L-x)+\frac{w\left(L-x\right)^2}{2},\quad "
                      r"I=\frac{bh^3}{12}",),
    "pp_plate": (r"\sigma_{\theta\theta}=\frac{\sigma}{2}\left(1+\frac{a^2}{r^2}\right)-"
                 r"\frac{\sigma}{2}\left(1+3\frac{a^4}{r^4}\right)\cos 2\theta",),
    "pp_buildingwind": (r"p(z)=\frac{1}{2}\rho U(z)^2C_p,\quad "
                        r"U(z)=U_{10}\frac{\ln\left(z/z_0\right)}{\ln\left(10/z_0\right)}",),
    "pp_electronics": (r"\Delta T=P\left(R_{jc}+R_{\mathrm{spread}}(d)+\frac{1}{hA(d)}\right)",),
    "pp_datacenter": (r"T(x)=T_{\mathrm{sup}}+\frac{P_{\mathrm{tot}}\,x/L}{\dot m c_p}",),
    "pp_granular": (r"p_w(z)=\frac{\gamma R}{2\mu K}\left(1-e^{-2\mu Kz/R}\right)",),
    "pp_mill": (r"p(\theta,z)=\rho gR\left(1+\left|\sin\theta\right|\right)",),
    "pp_freesurface": (r"\frac{dh}{dx}=\frac{S_0-S_f}{1-\mathrm{Fr}^2},\quad "
                       r"S_f=\frac{n^2Q^2}{A^2R^{4/3}}",),
    "pp_cardiac": (r"\frac{\partial V}{\partial t}=D\frac{\partial^2V}{\partial x^2}+kV\left(1-\frac{V}{1.2}\right)"
                   r"-0.08VR,\quad \frac{\partial R}{\partial t}=0.008\left(V-0.3R\right)",),
    "pp_aorta": (r"\Delta p(x)=\int_0^L\frac{128\mu Q}{\pi d(x)^4}\,dx+1.2\cdot\frac{1}{2}\rho"
                 r"\left(v_t^2-v_0^2\right)",),
    "pp_eddycurrent": (r"J(z)=J_0e^{-z/\delta},\quad \delta=\sqrt{\frac{2}{\omega\mu\sigma}}",),
    "pp_pump": (r"H=\frac{u_2\left(su_2-c_m/\tan\beta_2\right)}{g},\quad \Delta p=\rho gH\eta_h",),
    "pp_compressor": (r"\Delta p_s=\rho U\left(w_2-w_1\right)\chi,\quad "
                      r"D=1-\frac{w_2}{w_1}+\frac{\Delta w}{2\sigma w_1}",),
    "pp_valve": (r"\frac{p}{p_u}=1-2x\frac{A_t}{A_b},\quad "
                 r"\Delta K=K\left(\frac{A_b}{A_t}-1\right)^2",),
    "pp_carcrash": (r"F_m=9.6\,\sigma_y\,t^{5/3}b^{1/3},\quad \varepsilon(x)=0.45\frac{x}{x_{\mathrm{crush}}}",),
    "pp_semiconductor": (r"C(x,t)=C_s\,\mathrm{erfc}\left(\frac{x}{2\sqrt{Dt}}\right)",),
    "pp_chippackaging": (r"\tau=\frac{E\,\Delta\alpha\,\Delta T}{1+t_s/t_d}f(\mathrm{edge}),\quad "
                         r"\sigma_{\mathrm{peel}}\propto\left(1-\frac{|x-L/2|}{L/2}\right)^{-0.35}",),
    "pp_battery": (r"\frac{\partial c}{\partial t}=\frac{D}{r^2}\frac{\partial}{\partial r}"
                   r"\left(r^2\frac{\partial c}{\partial r}\right),\quad "
                   r"\left.-D\frac{\partial c}{\partial r}\right|_{R}=j",),
    "pp_heatpump": (r"T(x)=T_{\mathrm{sup}}-\frac{1}{\dot m c_p}\int_0^x\dot Q(x')\,dx',\quad "
                    r"T_{\mathrm{cond}}\leq T\leq T_{\mathrm{sup}}",),
    "pp_refrigeration": (r"T(x)=T_{\mathrm{evap}}+\mathrm{SH}\cdot\frac{\max\left(0,\,x-x_s\right)}{1-x_s}",),
    "pp_welding": (r"T=T_0+\frac{q}{2\pi kR}\exp\left(-\frac{v(R+x)}{2\alpha}\right)",),
    "pp_hotrolling": (r"p(x)=\frac{\sigma_f}{\sqrt{3}}\cdot1.15\,e^{2\mu|x-x_n|/l}\left(1-\frac{x}{2R}\right)",),
    "pp_casting": (r"\rho c_{\mathrm{eff}}\frac{\partial T}{\partial t}=k\frac{\partial^2T}{\partial x^2},\quad "
                   r"c_{\mathrm{eff}}=c+\frac{L}{T_l-T_s}g(T)",),
    "pp_composite": (r"\sigma_k=\overline{Q}_k\left(\varepsilon^0+z\kappa\right),\quad "
                     r"\mathbf{N}=\mathbf{A}\varepsilon^0+\mathbf{B}\kappa,\quad "
                     r"\mathbf{M}=\mathbf{B}\varepsilon^0+\mathbf{D}\kappa",),
    "pp_fatigue": (r"\sigma_{\mathrm{loc}}=K_t\,\sigma_{\mathrm{nom}}\,g(x),\quad "
                   r"N=\left(\frac{\sigma_a}{\sigma_f}\right)^{1/b},\quad D=\sum\frac{n}{N}",),
    "pp_fracture": (r"\sigma_{yy}=\frac{K_I}{\sqrt{2\pi r}}\cos\frac{\theta}{2}"
                    r"\left(1+\sin\frac{\theta}{2}\sin\frac{3\theta}{2}\right),\quad K_I=\sigma\sqrt{\pi a}",),
    "pp_marine": (r"\nabla^2\varphi=0,\quad \frac{\partial\varphi}{\partial n}=-U\mathbf{n},\quad "
                  r"C_p=1-\frac{\left|\nabla\varphi\right|^2}{U^2}",),
    "pp_offshore": (r"p=-\rho gz+\frac{1}{2}\rho gH\,e^{kz}\cos(\omega t)\cos\theta,\quad "
                    r"k=\frac{\omega^2}{g}",),
    "pp_separator": (r"v_s=\frac{2\left(1-\rho_g/\rho_l\right)gr^2}{9\mu},\quad \phi=\frac{z-v_s t}{D}",),
    "pp_reactor": (r"\frac{dX}{dx}=\frac{k(T)\left(1-X\right)}{u},\quad "
                   r"T=T_{\mathrm{in}}+\Delta T_{ad}\left(1-e^{-kx/u}\right)",),
    "pp_brain": (r"p_{O_2}(r)=p_{O_2,c}-\frac{M}{4D\alpha}\left(R_t^2-r^2\right)-"
                 r"\frac{Mr_c^2}{2D\alpha}\ln\frac{r}{r_c}",),

    # ---- Space & Propulsion: os subsistemas de um veículo lançador -------------------------------------------
    "pp_thermalshield": (r"q''=C\sqrt{\frac{\rho}{R_n}}V^3,\quad "
                         r"T=T_0+\frac{2q''}{k}\sqrt{\alpha t}\;\mathrm{ierfc}\left(\frac{x}{2\sqrt{\alpha t}}\right)",),
    "pp_cryotank": (r"\dot Q=\frac{T_\infty-T_c}{\frac{r_2-r_1}{4\pi k r_1r_2}+\frac{1}{4\pi r_2^2h}},\quad "
                    r"T(r)=T_c+\frac{\dot Q}{4\pi k}\left(\frac{1}{r}-\frac{1}{r_1}\right)",),
    "pp_spacethermal": (r"ktw\frac{d^2T}{dx^2}=2\varepsilon\sigma\left(T^4-T_s^4\right)w,\quad "
                        r"-ktw\left.\frac{dT}{dx}\right|_{0}=P+\alpha_sS wL",),
    "pp_slosh": (r"\omega^2=gk\tanh(kh),\quad k=\frac{\varepsilon}{R},\quad "
                 r"J_1'\left(\varepsilon\right)=0,\quad \eta=A\,J_1(kr)\cos\theta",),
    # ---- Multiphysics: o acoplamento como campo --------------------------------------------------------------
    "pp_cht": (r"C_h\frac{dT_h}{dx}=-h\left(T_h-T_w\right),\quad C_c\frac{dT_c}{dx}=h\left(T_c-T_w\right),\quad "
               r"k_wt_w\frac{d^2T_w}{dx^2}+h\left(T_h-T_w\right)+h\left(T_c-T_w\right)=0",),
    "pp_aeroelastic": (r"L'(y)=q\,c_0\,2\pi\alpha\sqrt{1-\left(\frac{2y}{b}\right)^2},\quad "
                       r"EI\,w''=M(y),\quad GJ\,\theta''=\tau(y),\quad "
                       r"U_D=\sqrt{\frac{\pi^2GJ}{2\rho b^2c^2ea}}",),
    "pp_poroelastic": (r"\frac{\partial u}{\partial t}=c_v\frac{\partial^2u}{\partial z^2},\quad "
                       r"u=\sum_{m=1,3,\dots}\frac{4p_0}{m\pi}\sin\frac{m\pi z}{2H}"
                       r"e^{-m^2\pi^2T_v/4}",),
    "pp_thermalstress": (r"\sigma(z)=\frac{E\alpha}{1-\nu}\left(T_m-T(z)\right),\quad "
                         r"T_m=\frac{1}{t}\int_0^tT(z)\,dz",),
    # ---- alta fidelidade: a referência é o solver ---------------------------------------------------------------
    "pp_channelbump": (r"\nabla\cdot\mathbf{u}=0,\quad "
                       r"\rho\left(\mathbf{u}\cdot\nabla\right)\mathbf{u}=-\nabla p+\mu\nabla^2\mathbf{u},"
                       r"\quad C_p=\frac{p-p_\infty}{\frac{1}{2}\rho U^2}",),
    "pp_contact2d": (r"p_n\geq0,\quad g_n\geq0,\quad p_n\,g_n=0,\quad "
                     r"\left|p_t\right|\leq\mu\,p_n,\quad \bar p=\frac{p_n}{E\,\delta/h}",),
    # ---- dado de campanha: o campo é o que o solver escreveu, não uma forma que este repositório fecha -------------
    "pp_reservoir_opm": (r"\frac{\partial}{\partial t}\left(\frac{\phi S_\alpha}{B_\alpha}\right)="
                         r"\nabla\cdot\left(\frac{k\,k_{r\alpha}}{\mu_\alpha B_\alpha}\nabla p\right)+q_\alpha,"
                         r"\quad \alpha\in\left\{w,g\right\}",),
    "pp_cavity_ghia": (r"\nabla\cdot\mathbf{u}=0,\quad "
                       r"\left(\mathbf{u}\cdot\nabla\right)\mathbf{u}=-\nabla p+"
                       r"\frac{1}{\mathrm{Re}}\nabla^{2}\mathbf{u},\quad "
                       r"\left.\mathbf{u}\right|_{y=H}=(U,0),\quad \mathrm{Re}=\frac{UL}{\nu}",),
    # ---- validação externa: o campo foi resolvido fora daqui, na plataforma da a commercial physics-AI platform ----------------------------------
    "pp_shift_wing": (r"\nabla\cdot\left(\rho\mathbf{u}\right)=0,\quad "
                      r"\nabla\cdot\left(\rho\mathbf{u}\otimes\mathbf{u}\right)=-\nabla p+"
                      r"\nabla\cdot\left[\left(\mu+\mu_t\right)\left(\nabla\mathbf{u}+"
                      r"\nabla\mathbf{u}^{T}-\frac{2}{3}\nabla\cdot\mathbf{u}\,\mathbf{I}\right)\right],\quad "
                      r"C_p=\frac{p-p_\infty}{\frac{1}{2}\rho_\infty U_\infty^{2}}",),
}

__all__ = ["EQUATIONS"]
