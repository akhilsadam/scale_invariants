import os
def understand_env():
    return (
        os.environ.get('version', '0.0.0'),
        os.environ.get('task', 0),
        os.environ.get('save_path', 'save')
    )