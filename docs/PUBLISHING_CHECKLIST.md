# Checklist before creating a PUBLIC GitHub Link-to-Code

- [ ] Obtain author authorization for sharing all raw prediction tables,
      historical image filenames, exact original manifest, and executable code.
- [ ] Review the raw manifest for absolute Google Drive mount paths, image names,
      identifiers and licensing/privacy risks. If redacted, update checksum
      references, original-file provenance, and retest; do not claim changed
      content retains the original digest.
- [ ] Confirm rights to distribute derived AMDNet23 prediction data, code and
      downloaded model architecture/weights references. Select an approved
      license. **No open-source license has been assigned here.**
- [ ] Run `python code/verify_checksums.py` and `python code/reproduce_all.py`.
- [ ] Decide whether the editor expects a code link to include training plus
      evaluation. Training notebooks are present but raw images/weights and
      historical environment are not bundled.
- [ ] Set up a GitHub repository; upload extracted folders/files (not ZIP only).
- [ ] Enable the GitHub Actions verification and confirm PASS.
- [ ] Test the actual public repository URL from a logged-out/incognito browser.
- [ ] Update README with journal publication DOI if/when assigned.
- [ ] Generate a Link-to-Code PDF from the **actual URL** for the OJS requirement.
