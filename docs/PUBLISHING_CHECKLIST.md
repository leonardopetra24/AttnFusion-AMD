# Repository maintenance and release checks

This checklist is intended for repository maintainers. It is not a record of completed authorization or remote verification.

- Confirm rights-holder approval for sharing code, notebooks, original image identifiers and paths, manifests, and derived prediction data. Review historical notebook outputs and Git history for sensitive information. If redaction is necessary, document it and regenerate the relevant checksums without claiming the redacted material remains byte-identical to the original.
- Establish licensing only with the approval of the appropriate rights holders. Dataset terms are separate.
- Before a release, run `python code/verify_checksums.py`, `python code/verify_c3.py`, and `python code/reproduce_all.py`. Review the results in GitHub Actions and confirm public access while logged out.
- Verify author metadata and numerical statements against the final manuscript. Update citation metadata when journal publication details become available.
- Preserve historical evidence, record changes to supplemental files, and use a versioned release or commit when referencing the repository.
