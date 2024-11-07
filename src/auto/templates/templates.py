import os
from jinja2 import Environment, FileSystemLoader

env = Environment(loader=FileSystemLoader('src/auto/templates'))

script_folder = 'src/auto/tmp'
sg_engine_filename = 'src/auto/tmp/sg_engine.sh'

def sg_engine(**kwargs):
    template = env.get_template('sg_engine.jinja')
    return sg_engine_filename, template.render(**kwargs)

class Bash():
    def __init__(self, **kwargs):
        self.kwargs = kwargs
    def __enter__(self, filename, script):
        self.write_script(filename, script)
        self.filename = filename
        return self.filename
    
    def __exit__(self):
        self.delete_script()

    def write_script(self, filename, script):
        os.makedirs(script_folder, exist_ok=True)
        with open(filename, 'w') as f:
            f.write(script)
        os.system(f'chmod +x {filename}')
    
    def delete_script(self):
        assert self.filename is not None
        assert os.path.exists(self.filename)
        assert self.filename.contains('/tmp/')
        sleep(4)
        os.system(f'rm {self.filename}')