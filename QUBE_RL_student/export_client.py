"""Copy the stdlib client files and exported actors next to student_client.py.

    python export_client.py
The hardware laptop then needs only the repository root files:
student_client.py, qube_connection.py, qube_modes.py, pure_policy.py and
client_models/{ddpg,sac}_actor.json.
"""
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main():
    shutil.copyfile(HERE / 'rl' / 'pure_policy.py', ROOT / 'pure_policy.py')
    shutil.copyfile(HERE / 'rl' / 'modes.py', ROOT / 'qube_modes.py')
    (ROOT / 'client_models').mkdir(exist_ok=True)
    for path in sorted((HERE / 'models').glob('*_actor.json')):
        shutil.copyfile(path, ROOT / 'client_models' / path.name)
        print('copied', path.name)


if __name__ == '__main__':
    main()
