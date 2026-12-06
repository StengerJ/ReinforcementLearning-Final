"""Offline nonlinear QUBE teaching environment. No Quanser imports or hardware I/O.

State: [theta, theta_dot, alpha, alpha_dot], SI; alpha=0 upright.
RL action: one normalized scalar in [-1,1]; voltage=action*voltage_limit.
See the student README and course slides for task and transfer limitations.
"""
from dataclasses import dataclass, asdict, field
import math
import numpy as np

K = np.array([.99, .63, -18., -1.35])
P = np.array([
    [1318.36318024618,443.312111848143,-5388.84291266153,-460.822747598122],
    [443.312111848143,302.730279031,-4107.77786468288,-363.205799141346],
    [-5388.84291266153,-4107.77786468288,72828.4453687429,6547.86657364284],
    [-460.822747598122,-363.205799141346,6547.86657364284,615.946851326148]])


def wrap(angle):
    return (angle + np.pi) % (2*np.pi) - np.pi


@dataclass(frozen=True)
class Parameters:
    # Nominal repository model, NOT identified QUBE-Servo 3 parameters.
    arm_mass: float = .095
    arm_length: float = .085
    pendulum_mass: float = .024
    pendulum_length: float = .129  # full rod length, not COM distance
    motor_inertia: float = 2e-6
    gravity: float = 9.81
    resistance: float = 7.5
    torque_constant: float = .0422
    back_emf_constant: float = .0422
    arm_damping: float = 1e-4  # illustrative additional viscous friction
    pendulum_damping: float = 0.

    def __post_init__(self):
        for name, value in asdict(self).items():
            if not np.isfinite(value) or value < 0 or (name not in
                    ('arm_damping','pendulum_damping','motor_inertia') and value == 0):
                raise ValueError(f'Invalid parameter {name}')
        a,b,c,_ = self.coefficients()
        if a*b <= c*c:
            raise ValueError('Mass matrix must be positive definite')

    def coefficients(self):
        m,l,r = self.pendulum_mass,self.pendulum_length,self.arm_length
        return (self.motor_inertia+(self.arm_mass/3+m)*r*r,
                m*l*l/3, m*r*l/2, m*self.gravity*l/2)


@dataclass(frozen=True)
class Config:
    ts: float = .002
    substeps: int = 4
    duration: float = 10.
    task: str = 'balance'
    voltage_limit: float = 15.
    encoder_counts: int = 2048  # configurable nominal resolution
    angle_noise_std: float = 0.
    velocity_filter_rate: float = 100.
    estimator_reset: str = 'hardware_zero'  # or warm: no first-read transient
    pendulum_limit_deg: float = 45.
    arm_limit_rad: float = math.pi  # classroom constraint, not historical hardware gate
    speed_limit: float = 100.  # numerical/classroom guard
    failure_penalty: float = 10.
    parameters: Parameters = field(default_factory=Parameters)

    def __post_init__(self):
        if self.ts != .002:
            raise ValueError('This hardware-matched assignment uses Ts=0.002 s')
        if isinstance(self.substeps,bool) or not isinstance(self.substeps,int) or self.substeps<1:
            raise ValueError('substeps must be a positive integer')
        if self.task != 'balance' or self.estimator_reset not in ('hardware_zero','warm'):
            raise ValueError('Invalid task or estimator reset mode')
        for name in ('duration','voltage_limit','velocity_filter_rate','pendulum_limit_deg','arm_limit_rad','speed_limit'):
            if not np.isfinite(getattr(self,name)) or getattr(self,name)<=0:
                raise ValueError(f'{name} must be positive and finite')
        if self.voltage_limit>15 or self.pendulum_limit_deg>180:
            raise ValueError('voltage limit <=15 V; angle limit <=180 degrees')
        if not isinstance(self.encoder_counts,int) or self.encoder_counts<0:
            raise ValueError('encoder_counts: 0 disables quantization, otherwise positive integer')
        if not np.isfinite(self.angle_noise_std) or self.angle_noise_std<0:
            raise ValueError('Invalid noise standard deviation')
        if not np.isfinite(self.failure_penalty) or self.failure_penalty<0:
            raise ValueError('Invalid failure penalty')


def dynamics(x, voltage, p=Parameters()):
    """Euler-Lagrange mass-matrix equations, transformed phi=-theta.

    Corrects the old simulator's sign on the pendulum pd*td coupling term.
    Motor inductance, dry friction, thermal and amplifier dynamics are omitted.
    """
    a,b,c,d = p.coefficients()
    pd,alpha,ad = -x[1],x[2],x[3]
    s,co = np.sin(alpha),np.cos(alpha)
    torque = p.torque_constant/p.resistance*(voltage-p.back_emf_constant*pd)-p.arm_damping*pd
    mass = np.array([[a+b*s*s,c*co],[c*co,b]])
    rhs = [torque-2*b*s*co*pd*ad+c*s*ad*ad,
           d*s+b*s*co*pd*pd-p.pendulum_damping*ad]
    pdd,add = np.linalg.solve(mass,rhs)
    return np.array([x[1],-pdd,ad,add])


def energy(x, p=Parameters()):
    a,b,c,d = p.coefficients()
    pd,alpha,ad = -x[1],x[2],x[3]
    return .5*(a+b*np.sin(alpha)**2)*pd**2+c*np.cos(alpha)*pd*ad+.5*b*ad**2+d*np.cos(alpha)


def rk4(x, voltage, h, p):
    k1=dynamics(x,voltage,p); k2=dynamics(x+h*k1/2,voltage,p)
    k3=dynamics(x+h*k2/2,voltage,p); k4=dynamics(x+h*k3,voltage,p)
    return x+h*(k1+2*k2+2*k3+k4)/6


class QubeEnv:
    """Gymnasium-style API without a Gymnasium dependency.

    reset(seed=...) -> (observation, info)
    step(action) -> (observation, reward, terminated, truncated, info)
    Observation is the estimated four-state vector, never simulator velocities.
    True state is in info for diagnostics; students must not feed it to a policy.
    """
    def __init__(self, config=None):
        self.config=config or Config()
        self.rng=np.random.default_rng()
        self.done=True
        self.previous_action=0.

    def _observe(self):
        cfg=self.config
        # Synthetic PAL raw angles: motorPosition=-theta, pendulumPosition=alpha+pi.
        raw=np.array([-self.x[0],self.x[2]+np.pi])
        raw+=self.rng.normal(0,cfg.angle_noise_std,2)
        if cfg.encoder_counts:
            quantum=2*np.pi/cfg.encoder_counts
            raw=np.rint(raw/quantum)*quantum
        theta,alpha=-raw[0],wrap(raw[1]-np.pi)
        values=np.array([theta,alpha])
        if self.first_read and cfg.estimator_reset=='warm':
            self.memory[:,0]=values
        rate,ts=cfg.velocity_filter_rate,cfg.ts
        velocities=(2*rate*(values-self.memory[:,0])-(rate*ts-2)*self.memory[:,1])/(rate*ts+2)
        self.memory[:,0],self.memory[:,1]=values,velocities
        self.first_read=False
        self.obs=np.array([theta,velocities[0],alpha,velocities[1]],dtype=np.float64)
        self.raw_angles=raw
        return self.obs.copy()

    def reset(self, *, seed=None, options=None):
        if seed is not None:self.rng=np.random.default_rng(seed)
        options=options or {}
        if 'state' in options:
            x=np.asarray(options['state'],dtype=float)
            if x.shape!=(4,) or not np.isfinite(x).all():raise ValueError('Finite four-state reset required')
            self.x=x.copy()
        else:
            self.x=self.rng.uniform([-0.02,-.02,-.035,-.02],[.02,.02,.035,.02])
        self.k=0;self.elapsed=0.;self.done=False;self.previous_action=0.
        self.memory=np.zeros((2,2));self.first_read=True
        obs=self._observe()
        return obs,self._info('reset',0.,0.)

    def _info(self, reason, requested, applied):
        return dict(simulated=True,time_s=self.elapsed,nominal_time_s=self.k*self.config.ts,sample=self.k,
                    state_true=self.x.copy(),raw_angles=self.raw_angles.copy(),
                    V_estimate=float(self.obs@P@self.obs),voltage_requested=requested,
                    voltage_applied=applied,reason=reason)

    def step(self, action):
        if self.done:raise RuntimeError('Call reset before step or after episode end')
        value=np.asarray(action,dtype=float)
        if value.size!=1 or not np.isfinite(value).all():raise ValueError('One finite scalar action required')
        requested=float(value.reshape(-1)[0])*self.config.voltage_limit
        if not np.isfinite(requested):raise ValueError('Requested voltage overflow')
        applied=float(np.clip(requested,-self.config.voltage_limit,self.config.voltage_limit))
        cfg=self.config;h=cfg.ts/cfg.substeps;reason='running';start_time=self.elapsed
        # Stop on a guard crossing at an integration node, not just at 2-ms endpoints.
        for _ in range(cfg.substeps):
            candidate=rk4(self.x,applied,h,cfg.parameters)
            if not np.isfinite(candidate).all():
                raise FloatingPointError('Nonfinite integration; episode must be discarded')
            self.x=candidate
            self.elapsed+=h
            if np.max(np.abs(self.x[[1,3]]))>cfg.speed_limit:reason='speed_guard';break
            if abs(self.x[0])>cfg.arm_limit_rad:reason='arm_limit';break
            if cfg.task=='balance' and abs(wrap(self.x[2]))>np.deg2rad(cfg.pendulum_limit_deg):
                reason='pendulum_limit';break
        self.k+=1
        obs=self._observe()
        # Teaching reward: state/action cost per unit time, not the ECC monitor.
        alpha=wrap(obs[2]);u=applied/cfg.voltage_limit
        cost=alpha**2+.05*obs[0]**2+.002*obs[1]**2+.002*obs[3]**2+.01*u*u
        terminated=reason!='running'
        reward=-(self.elapsed-start_time)*float(cost)-(cfg.failure_penalty if terminated else 0.)
        truncated=self.k>=math.ceil(cfg.duration/cfg.ts) and not terminated
        if truncated:reason='time_limit'
        self.done=terminated or truncated
        self.previous_action=u
        return obs,reward,terminated,truncated,self._info(reason,requested,applied)

    def close(self):
        self.done=True  # no hardware resource exists


def legacy_lqr(observation):
    """Reference voltage in volts, NOT normalized RL action."""
    return float(-K@np.asarray(observation))
