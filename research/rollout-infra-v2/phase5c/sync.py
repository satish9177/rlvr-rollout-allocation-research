"""Mirror a run directory into a private HF dataset repo, once or every N seconds."""

import sys
import time

from huggingface_hub import HfApi


def push(api, folder, repo, path):
    api.upload_folder(folder_path=folder, repo_id=repo, repo_type='dataset', path_in_repo=path,
                      commit_message=f'Sync {path}', ignore_patterns=['**/.phase3-tmp-*', '**/tmp*/**'])


def main():
    folder, repo, path, mode = sys.argv[1:5]
    api = HfApi()
    if mode == 'once':
        push(api, folder, repo, path)
        return
    while True:
        time.sleep(int(mode))
        try:
            push(api, folder, repo, path)
        except Exception as exc:  # A transient Hub failure must not stop the experiment.
            print(f'sync failed: {exc}', file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
