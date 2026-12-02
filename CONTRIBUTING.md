# How to Contribute

# Pull Requests

Please send in fixes or feature additions through Pull Requests.

## Adding prompts or backends

New prompts go in `PROMPTS` in `src/dataset.py` with a `task_id`,
`task_type`, `prompt` and the `expected` keywords of a correct answer. New
backends are a function that takes a prompt and returns `text`, `ttft_s`,
`total_s`, `input_tokens` and `output_tokens`, registered in
`default_backends`.

## Code reviews

All submissions, including submissions by project members, require review. We
use GitHub pull requests for this purpose. Consult
[GitHub Help](https://help.github.com/articles/about-pull-requests/) for more
information on using pull requests.
