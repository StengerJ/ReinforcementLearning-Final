"""Copy the stdlib controller code and the deployed actor next to the root student_client.py.

    python export_client.py

rl/controllers.py -> ../qube_controllers.py, rl/pure_policy.py -> ../pure_policy.py,
models/sac_actor.json -> ../client_models/sac_actor.json. The hardware laptop then
needs only the repository root (standard library, no numpy or torch).
"""
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main():
    shutil.copyfile(HERE / 'rl' / 'controllers.py', ROOT / 'qube_controllers.py')
    shutil.copyfile(HERE / 'rl' / 'pure_policy.py', ROOT / 'pure_policy.py')
    (ROOT / 'client_models').mkdir(exist_ok=True)
    shutil.copyfile(HERE / 'models' / 'sac_actor.json', ROOT / 'client_models' / 'sac_actor.json')
    print('exported qube_controllers.py, pure_policy.py, client_models/sac_actor.json')


if __name__ == '__main__':
    main()
