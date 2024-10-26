import os
import git

git_enabled = not os.environ.get('IS_CONTAINER', False)

def repo(repo_path, remote_name='origin', branch_name='main'):
    try:
        repo = git.Repo(repo_path)
        repo.remotes[remote_name].refs[branch_name]
        return repo
    except (git.exc.InvalidGitRepositoryError, IndexError):
        return ValueError(f"""Invalid git repository.
Make sure you have a repository, and there is a remote named {remote_name} and a branch named {branch_name}.
The easiest way to fix this is to clone the repository (from the appropriate tagged release).""")