import math
from numbers import Real
import select
import socket
import struct
import time
import uuid

COMMAND = struct.Struct('!16sBQQf')
REPLY = struct.Struct('!16sQQffQQQffB')
STARTUP, CONTROL, SHUTDOWN = 0, 1, 2
UPRIGHT, STOPPED = 1, 2
PERIOD = 1.0 / 500
MAX_QUEUED_PACKETS = 4096


def ddt_filter(value, memory, rate, dt):
    """PAL-equivalent derivative; memory contains previous input and output."""
    a_dt = rate * dt
    velocity = (2 * rate * (value - memory[0]) + (2 - a_dt) * memory[1]) / (2 + a_dt)
    memory[0], memory[1] = value, velocity
    return velocity, memory


class ServerStopped(RuntimeError):
    pass


class QubeConnection:
    def __init__(self, server_ip, port=5005):
        self.address = (server_ip, port)
        self.sock = None
        self._reset()

    def _reset(self):
        self.token = uuid.uuid4().bytes
        self.command_id = self.sample_id = 0
        self.sample_ns = self.origin_ns = None
        self.pending_state = self.last_state = self.cycle_time = None
        self.theta_memory = [0., 0.]
        self.alpha_memory = [0., 0.]

    def _send(self, kind, source_id, voltage):
        self.command_id += 1
        self.sock.send(COMMAND.pack(self.token, kind, self.command_id, source_id, voltage))

    def __enter__(self):
        if self.sock is not None:
            raise RuntimeError('This Qube connection is already open.')
        self._reset()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.sock.connect(self.address)
            # Preserve Friday's five zero-voltage startup packets.
            for _ in range(5):
                self._send(STARTUP, 0, 0.)
                time.sleep(PERIOD)
            self.sock.settimeout(.1)
            while True:
                try:
                    self.pending_state = self._receive_newest()
                    if self.pending_state is None:
                        continue
                    self.sock.setblocking(False)
                    return self
                except socket.timeout:
                    self._send(STARTUP, 0, 0.)
        except BaseException:
            self.close()
            raise

    def _decode(self, data):
        if len(data) != REPLY.size:
            raise ValueError('Unexpected packet format. Replace the server and client together.')
        token, command_id, sample_id, theta_raw, alpha_raw, acquired_ns, source_id, age_ns, requested, applied, flags = REPLY.unpack(data)
        if token != self.token:
            return None
        if flags & STOPPED:
            raise ServerStopped('Qube server stopped. Check its console for the reason.')
        if sample_id == 0 or acquired_ns == 0 or not all(math.isfinite(v) for v in (theta_raw, alpha_raw, requested, applied)):
            raise ValueError('Invalid encoder reply.')
        return dict(sample_id=sample_id, acquired_ns=acquired_ns,
                    theta=-theta_raw, alpha=alpha_raw % (2 * math.pi) - math.pi,
                    motor_raw=theta_raw, pendulum_raw=alpha_raw,
                    requested_voltage=requested, applied_voltage=applied,
                    applied_command_id=command_id, command_sample_id=source_id,
                    command_age_s=age_ns / 1e9 if age_ns else None,
                    voltage_limit=10.0 if flags & UPRIGHT else 15.0,
                    upright_seen=bool(flags & UPRIGHT))

    def _receive_newest(self):
        newest = self._decode(self.sock.recv(1024))
        for _ in range(MAX_QUEUED_PACKETS - 1):
            if not select.select([self.sock], [], [], 0)[0]:
                break
            packet = self._decode(self.sock.recv(1024))
            if packet is not None and (newest is None or packet['sample_id'] > newest['sample_id']):
                newest = packet
        return newest

    def receive(self):
        if self.cycle_time is not None:
            target = self.cycle_time + PERIOD
            remaining = target - time.perf_counter()
            if remaining > .0005:
                time.sleep(remaining - .0005)
            while time.perf_counter() < target:
                pass
        now = time.perf_counter()
        control_dt = PERIOD if self.cycle_time is None else now - self.cycle_time
        self.cycle_time = now
        state = self.pending_state
        self.pending_state = None
        try:
            queued = self._receive_newest()
            if queued is not None and (state is None or queued['sample_id'] > state['sample_id']):
                state = queued
        except (BlockingIOError, socket.timeout):
            pass
        new_sample = state is not None and state['sample_id'] > self.sample_id
        if new_sample:
            ns = state['acquired_ns']
            if self.sample_ns is not None and ns <= self.sample_ns:
                raise ValueError('Measurement time went backwards.')
            measurement_dt = PERIOD if self.sample_ns is None else (ns - self.sample_ns) / 1e9
            if self.origin_ns is None:
                self.origin_ns = ns
                self.theta_memory[0] = state['theta']
                self.alpha_memory[0] = state['pendulum_raw']
            theta_dot, self.theta_memory = ddt_filter(state['theta'], self.theta_memory, 100, measurement_dt)
            alpha_dot, self.alpha_memory = ddt_filter(state['pendulum_raw'], self.alpha_memory, 100, measurement_dt)
            state.update(theta_dot=theta_dot, alpha_dot=alpha_dot,
                         time_s=(ns - self.origin_ns) / 1e9,
                         sample_dt=measurement_dt, measurement_dt=measurement_dt)
            self.sample_id, self.sample_ns = state['sample_id'], ns
            self.last_state = dict(state)
        if self.last_state is None:
            raise RuntimeError('No initial measurement. Connect before running the loop.')
        result = dict(self.last_state)
        result.update(new_sample=new_sample, dt=control_dt)
        return result

    def send_voltage(self, voltage):
        if isinstance(voltage, bool) or not isinstance(voltage, Real):
            raise ValueError('Set voltage to a finite numeric value in volts.')
        try:
            voltage = float(voltage)
        except OverflowError as error:
            raise ValueError('Voltage must be finite.') from error
        if not math.isfinite(voltage):
            raise ValueError('Voltage must be finite.')
        if self.sample_id == 0:
            raise RuntimeError('Receive a measurement before sending a voltage.')
        self._send(CONTROL, self.sample_id, max(-15., min(15., voltage)))

    def close(self):
        if self.sock is None:
            return
        try:
            for _ in range(3):
                try:
                    self._send(SHUTDOWN, 0, 0.)
                except OSError:
                    break
        finally:
            self.sock.close()
            self.sock = None

    def __exit__(self, *unused):
        self.close()
