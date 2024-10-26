import os
import repo.git_utils as gl

repo = gl.repo(os.getcwd())
version_data, source_modified_flag = gl.tag_and_version(repo)
