QUBE-SERVO 3 -- STUDENT CLIENT GUIDE
==================================
Reviewed against the supplied code: November 30, 2026.

1. WHAT RUNS WHERE
------------------
Student laptop --> campus network (UDP 5005) --> instructor computer --> QUBE

The instructor computer is physically connected to the QUBE. Its server reads
encoders and applies voltage. Your client receives measurements, estimates
velocities and computes the next command. These clients control real hardware;
they are not simulators. A mobile hotspot is not required if the existing
network allows communication between the computers.

IMPORTANT -- CURRENT SERVER LIMITATIONS
The supplied server.py has no communication-loss timeout and no automatic
post-capture angle-abort shutdown. It can retain the last commanded voltage
after a lost connection. Ctrl+C on the instructor's server has also been
observed not to respond while the server waits for a packet.

Do not begin a hardware session until the instructor explicitly authorizes it
and confirms the stopping procedure. Do not assume closing your laptop,
ending Python, or losing Wi-Fi stops the motor. If software stopping fails,
the instructor must disconnect QUBE power before force-ending server Python.
This README documents the current code; it does not fix these limitations.

2. FILES AND REQUIREMENTS ON YOUR LAPTOP
---------------------------------------
Keep these files together in one folder:

  student_client.py   Starting template for your own controller; sends 0 V
                     until you replace the indicated control-logic section.
  carter_example.py   Supplied swing-up/LQR example; commands the real motor
                     and writes a CSV recording on your laptop.
  qube_connection.py  Shared communication and state-estimation helper.
                     Required beside either client; do not modify it unless
                     instructed, and use the instructor's matching version.

You need Python 3. Python 3.11 matches the instructor's project environment.
The two network clients use only Python's standard library. You do NOT need
Quanser drivers, the Quanser Python SDK, NumPy, pip installs, or a virtual
environment to run these clients.

Other files in this folder:

  server.py          Instructor only. Opens the physically attached QUBE.
  carter_local.py    Direct-hardware example for the computer attached to QUBE.
                     Not the student network client; requires the instructor's
                     Quanser/PAL environment and existing dependencies.

Do not launch server.py or carter_local.py on your laptop for this assignment.
Do not mix different server/helper versions; the binary packet formats must
match. Only one student client can use a server session at a time.

3. CONFIGURE THE NETWORK ADDRESS
--------------------------------
Ask the instructor for the current IP address before each session.
The last checked instructor Wi-Fi address was 10.50.3.114 on November 30, 2026.
It can change when the computer reconnects or switches networks.

Near the top of whichever client you will use, set:

  SERVER_IP = '10.50.3.114'   # Replace if the instructor supplies a new address.
  PORT = 5005

This is the INSTRUCTOR computer's address, not your own laptop's address.
Do not use 0.0.0.0, localhost or 127.0.0.1 on a separate student laptop.
The server's 0.0.0.0 listening address means all local IPv4 interfaces; it is
not an address for students to connect to.

Use a campus connection approved by the instructor. Being on the same Wi-Fi
or having internet access does not prove that peer-to-peer UDP is allowed.
Campus client isolation, routing rules, or the instructor's Windows Firewall
may block UDP 5005. Let the instructor/IT handle network policy changes;
do not disable firewalls or change ports independently.

4. RUN A CLIENT -- WINDOWS POWERSHELL
-------------------------------------
Open PowerShell in the folder containing your downloaded client files.
If the folder name contains spaces, put its path in quotes when using cd.

Check Python:

  py -3 --version

Wait until the instructor says the server is ready and it is your turn.
Run ONE of the following, not both:

  py -3 -B .\student_client.py

or, only when the instructor asks you to run the reference controller:

  py -3 -B .\carter_example.py

If the py launcher is unavailable but Python 3 is on PATH, use:

  python --version
  python -B .\student_client.py

The -B option suppresses Python bytecode-cache files; it does not suppress
the CSV written by carter_example.py. The untouched student_client.py has no
regular state display and writes no data file. A quiet terminal does not
necessarily mean it failed. The duration is 120 seconds after connection by
default, controlled by DURATION_S in each client. Connection startup itself
can wait/retry indefinitely; do not leave it waiting unattended.

On macOS/Linux, from the same file folder, the equivalent command is:

  python3 -B ./student_client.py

5. OPTIONAL VIRTUAL ENVIRONMENT
-------------------------------
A virtual environment is optional; no additional client packages are needed.
If you prefer one, in the client folder run:

  py -3 -m venv .venv
  .\.venv\Scripts\Activate.ps1
  python -B .\student_client.py

If PowerShell blocks activation, use the environment directly without changing
the execution policy:

  .\.venv\Scripts\python.exe -B .\student_client.py

You can also simply use py -3 without a virtual environment.

6. WRITE YOUR CONTROLLER
------------------------
In student_client.py, edit the section marked:

  #Write your control logic here
  voltage = 0.0

Compute a finite voltage in volts and retain the existing call:

  qube.send_voltage(voltage)

Keep the with QubeConnection(...) context, receive loop and exception handling.
Obtain instructor approval before using a new control law on the hardware.
The zero-voltage template is not a balancing controller; it will not stabilize
an upright pendulum. Its first CONTROL packet still enables the amplifier.

The state dictionary supplies:

  Key                  Units / interpretation
  -------------------  ----------------------------------------------------
  theta                rad; negative of the raw motor angle, relative to
                       the encoder origin reset by the instructor.
  theta_dot            rad/s; filtered motor velocity estimate.
  alpha                rad; pendulum angle wrapped into [-pi, pi), with
                       zero upright and approximately +/-pi hanging down.
  alpha_dot            rad/s; filtered pendulum velocity estimate.
  time_s               s; server measurement time relative to the first
                       measurement accepted by this client.
  dt                   s; elapsed client control-loop interval.
  measurement_dt       s; server acquisition interval between accepted fresh
                       measurements (nominal 0.002 for the first one).
  new_sample           True only when receive() accepts a newer measurement.
                       Otherwise the returned state is the previous state.
  sample_id            Server measurement identifier; gaps can occur.
  applied_voltage      V; command the server reports having written for the
                       received reply. Not an independently measured voltage,
                       and not necessarily the command you are about to send.
  voltage_limit        V; current command magnitude limit (15 or 10).
  upright_seen         Latched indication that the server has observed the
                       pendulum within +/-45 degrees of upright.
  command_sample_id    Measurement ID used to compute the reported command.
  command_age_s        Server-measured source-to-write age, or None if unknown.

The student template already assigns the four state components and several
timing/control fields to local variables. Use radians in control equations;
convert to degrees only for display. State order for the reference feedback:

  (theta, theta_dot, alpha, alpha_dot)

The server clips voltage to +/-15 V before upright is first seen, and +/-10 V
afterward. The 45-degree test changes this limit; it does NOT stop the server
after a subsequent fall. Keep gains, limits, filtering and helper behavior
unchanged unless the instructor explicitly authorizes a change.

The helper targets a 500 Hz (2 ms) client loop. This is not a guaranteed
real-time rate or an independently hardware-clocked 500 Hz measurement stream:
the server reads on requests, and networking/laptop scheduling affect timing.
Do not add blocking input, long sleeps or per-iteration console printing to
the feedback loop. Ask the instructor how to handle stale data; the supplied
code can continue sending commands using the last available measurement.

7. CARTER REFERENCE EXAMPLE AND RECORDINGS
-----------------------------------------
carter_example.py implements energy-based swing-up, then the supplied LQR
feedback with K=(0.99, 0.63, -18.0, -1.35). It requires no extra packages.
It is an executable hardware controller, not a plot or offline demonstration.

It computes its own derivative estimates from wrapped alpha with zero-initial
filter memory. The helper's state velocities use a different initialization
and raw pendulum angle. The CSV records both estimates; do not assume they
are identical or replace one with the other without discussing it.

The example saves carter_run_YYYYMMDD_HHMMSS.csv in the directory from which
you launched Python, after stopping, if any rows were collected. It stores
states, filtered velocities, mode, voltages, measurement/command IDs and
timing fields. Rows are collected in memory; an abruptly killed process may
not save them. Preserve an existing CSV before reusing its filename; the code
uses second-resolution names and opens the output in overwrite mode.

voltage_sent is a newly requested command. applied_voltage belongs to a
received server reply. Use command_id_sent, applied_command_id and
applied_source_sample_id to align commands; do not treat the two voltage
columns as simultaneous physical input measurements.

8. STOPPING AND TAKING TURNS
----------------------------
Press Ctrl+C in the client window for a normal stop, and tell the instructor.
The connection helper attempts three zero-voltage SHUTDOWN packets. These
are UDP packets: delivery is not guaranteed. A completed shutdown makes the
current server session exit; it does not leave that session ready for the
next student. The instructor must confirm a safe stop and manually restart
the server before another client connects.

Do not run two clients, reconnect repeatedly, or start a second controller
while another student is connected. The first accepted startup claims the
server session; another client can wait indefinitely until a fresh session.

If the QUBE continues moving or a stop is unresponsive, immediately alert the
instructor. The instructor must disconnect QUBE power if software stopping
fails. Closing a terminal or force-ending Python can skip cleanup.

9. TROUBLESHOOTING
------------------
"py/python is not recognized": Python 3 or its launcher is not available on
PATH. Check with the instructor; this assignment does not require pip packages.

"No module named qube_connection": keep qube_connection.py beside the client
you are running and check that you are using the correct downloaded folder.

"No module named quanser", "pal" or "numpy" on a student laptop: you may be
running server.py or carter_local.py instead of a network client.

Client waits or no measurements arrive: check the instructor's current IP,
port 5005, your turn, whether the server is ready, and network reachability.
Cancel with Ctrl+C and ask the instructor rather than repeatedly launching
clients. Ping failure alone does not diagnose UDP, and Test-NetConnection's
TCP port check does not test this UDP service.

"Unexpected packet format": obtain a matching set of server/client/helper
files from the instructor; do not edit the packet structures yourself.

"Qube server stopped": the server sent a STOPPED reply. Ask the instructor
why it stopped and wait for permission before reconnecting.

Connection reset/refused: ask the instructor to check the server and network
rules. Do not work around the error by running a local hardware server.

10. INSTRUCTOR ONLY -- SERVER PREPARATION
----------------------------------------
The instructor computer needs the installed Quanser SDK/hardware drivers.
Check its current Wi-Fi IPv4 address with ipconfig and communicate it to the
class. Do not use a WSL, disconnected, or link-local adapter address.

Stop any other local QUBE controller/server before opening the device. With
the current server limitations addressed operationally by the instructor,
the manual launch commands on the instructor computer are:

  cd C:\Users\romagnolir\qube_control
  .\.venv\Scripts\Activate.ps1
  python -B ".\teaching\Final Project\server.py"

Center the base, let the pendulum hang down, then type READY when prompted.
READY opens the QUBE and resets both encoder counts. The server listens on
all local IPv4 interfaces at UDP port 5005. Manually restart it between users.

No code was run and no firewall/hardware settings were changed to prepare
this guide. This guide is not evidence that network reachability or hardware
safety behavior has been validated.
