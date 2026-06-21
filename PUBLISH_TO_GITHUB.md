# Publish to GitHub

The local repository is prepared for:

```text
https://github.com/TyXia01/urban-shade-subgrid
```

## Create the empty repository

Open GitHub and create an empty repository under `TyXia01`:

```text
Repository name: urban-shade-subgrid
Description: Physically constrained subgrid reconstruction of urban shortwave shade
Visibility: Private until manuscript submission, or Public after review policy is decided
Initialize with README: No
Add .gitignore: No
Choose a license: No, unless you have decided the reuse license
```

Direct link:

```text
https://github.com/new?name=urban-shade-subgrid&description=Physically%20constrained%20subgrid%20reconstruction%20of%20urban%20shortwave%20shade
```

## Push from this prepared local repository

```powershell
cd D:\2026VegShading\urban_shade_subgrid_github_ready_20260621_173755
git push -u origin main
```

If Git asks for authentication, sign in through Git Credential Manager or install GitHub CLI and run:

```powershell
gh auth login
git push -u origin main
```

## Validate before or after pushing

```powershell
python -m pip install -e ".[stats]"
python -m pytest
```

The package was locally validated with:

```text
....s................................................
```

## Notes before making the repository public

- Raw data, LiDAR files, generated rasters, result folders, and manuscript Word files are excluded.
- City YAML files use `${DATA_ROOT}` placeholders instead of local drive paths.
- `PACKAGING_AUDIT_absolute_paths.csv` records remaining absolute-path-like strings, mostly notebook examples and Windows font fallbacks.
- Add a `LICENSE` file before making the repository public if you want to permit reuse.
