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
version_file = 'auto/version.yml'

def repo(repo_path):
    try:
        repo = git.Repo(repo_path)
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

    return commit1 != commit2
    
    
def load_version(f):
    version_data = yaml.load(open(f).read(), Loader=yaml.FullLoader)
    version = version_data.get('version','0.0.0')
    hversion = version_data.get('z_auto_version',None)
    
    if version == hversion:
        return version, version_data, False
    return version, version_data, True

def save_version(f, version, version_data):
    version_data['version'] = version
    version_data['z_auto_version'] = version
    with open(f,'w') as file:
        yaml.dump(version_data, file)
               
def tag_and_version(repo):
    if local_run not in repo.branches:
        repo.create_head(local_run)
    sm = source_modified(repo)
    
    version, version_data, v_edited = load_version(version_file)
        
    if sm:
        if not v_edited:
            version[2] += 1
        version_data['version'] = version
        version_data['z_auto_version'] = version
        save_version(version_file, version, version_data)
        repo.git.add(version_file)
        repo.git.commit(message=f'[auto] version update')
        repo.git.checkout(local_run)
        repo.git.merge(local_dev)
        tag = '.'.join([str(v) for v in version])
        repo.create_tag(tag)
        repo.git.checkout(local_dev)
        
    return version_data, sm

# parameters.z_tstat = time_stat(Weierstrass)
# 