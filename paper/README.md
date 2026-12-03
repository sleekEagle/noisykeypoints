# Paper (ICCV 2027)

- Plan: `outline.md`. Source: `main.tex` + `sec/*.tex`, macros in `macros.tex`, references in `refs.bib`, figure files in `figures/`, figure/table wrappers in `fig/`.
- Template: cvpr-org/author-kit commit `7f4a6a1` (CVPR 2027 kit; ICCV uses the same kit). Replace `cvpr.sty` / `ieeenat_fullname.bst` with the official ICCV 2027 kit when it is out.
- Build: `latexmk -pdf main.tex` (MiKTeX on the laptop). Review mode is on (anonymous, line numbers).
- `\TODO{...}` shows in red; disable in `preamble.tex` before submission.
