import os
import git
import yaml
import logging
logger = logging.getLogger('GIT')

## TODO need to figure out auto-push when SSH keys are not active... (both normally and in container)

git_enabled = not os.environ.get('IS_CONTAINER', False)
whoami = os.environ.get('USER', 'guest')

local_dev = f'{whoami}-auto-dev'
local_run = f'{whoami}-auto-run'
version_file = 'src/auto/repo/version.yml'
repo_path = '.'

skip_checks = ['src/auto/system_parameters.py', version_file]
_checks = ['src/ml/models/', 'src/ml/param/', 'src/ml/runners/', 'src/ml/iox/']
check = lambda x: any([s in x for s in _checks]) 

def repo(strict=True):
    os.system('wandb login')
    try:
        repo = git.Repo(repo_path)
        if strict:
            on_dev(repo)
            if repo.is_dirty():
                logger.warning(f"Repository is dirty. Committing changes.")
                repo.git.add(all=True)
                msg = input("MSG: ")
                repo.git.commit(message=f'[auto] {msg}')
        return repo
    except (git.exc.InvalidGitRepositoryError):
        repo = git.Repo.init(None)
        repo.config_writer().set_value('push', 'followTags', 'true').release()
        checkout_local_dev_branch(repo)
        return repo

# Make sure you have a repository, and there is a remote named {remote_name} and a branch named {branch_name}.
# The easiest way to fix this is to clone the repository (from the appropriate tagged release).""")

def on_dev(repo):
    assert local_dev == repo.head.ref.name, f"Expected to be on {local_dev}, but on {repo.head.ref.name}. Switch first."
        
def checkout_local_dev_branch(repo):
    local_dev = f'{whoami}-auto-dev'
    if local_dev not in repo.branches:
        repo.create_head(local_dev)
    repo.git.checkout(local_dev) 
    
def source_modified(repo):
    # check if local_dev is ahead of local_run
    if local_run not in repo.branches:
        return True
    commit1 = repo.heads[local_dev].commit
    commit2 = repo.heads[local_run].commit
    
    
    diff = repo.git.diff(name_only=True).split('\n')
    # remove skip_check files
    diff = [d for d in diff if check(d)]
    logger.info(f"Source diff: {diff}")
    # dirty = repo.is_dirty()
    # print(diff)
    smb = len(diff) > 0
    sm = commit1 != commit2 or smb
    return sm, smb
    
def load_version(f):
    version_data = yaml.load(open(f).read(), Loader=yaml.FullLoader)
    return version_data

def save_version(f, version_data):
    with open(f,'w') as file:
        yaml.dump(version_data, file)
               
def tag_and_version(repo, tag=True):
    if local_run not in repo.branches:
        repo.create_head(local_run)
        
    sm, smb = source_modified(repo)
    version_data = load_version(version_file)
    
    if (sm and tag) or smb:
        version = version_data['version']
        version[2] += 1
        version_data['version'] = version
        version_data['action'] = 0
    # update task number
    else:
        version_data['action'] += 1
    save_version(version_file, version_data)

    if tag:
        try:
            if sm:
                repo.git.add(version_file)
                repo.git.commit(message=f'[auto] version update')
                repo.git.checkout(local_run)
                repo.git.merge(local_dev)
                tag = '.'.join([str(v) for v in version])
                repo.create_tag(tag)
                repo.git.checkout(local_dev)
        except Exception as e:
            logger.error(f"Failed to update git and tag: {e}")
            repo.git.checkout(local_dev) 
    return version_data, sm

def get_save_path(version_data, strict, action_name, base_save_path):
    vs = [str(v) for v in version_data['version']]
    version = f'v-{".".join(vs)}{"" if strict else "a"}'
    fname =  f'{version}-{version_data["action"]}-{action_name}'
    sp = os.path.join(base_save_path, fname)
    logger.info(f'Save path: {sp}')
    os.makedirs(sp, exist_ok=True)
    return version, str(version_data["action"]), sp

def save_env(v, a, sp):
    env = {
        'version': v,
        'action': a,
        'save_path': sp
    }
    os.environ.update(env)
    

# parameters.z_tstat = time_stat(Weierstrass)
# 