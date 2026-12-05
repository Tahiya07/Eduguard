# EduGuard

EduGuard is an offline academic assistant for working with local course material. It supports student question answering and summaries, plus teacher tools for Bloom classification and assessment review.

## First run and local access

1. Start EduGuard and open **Access codes** from the home page or navigation.
2. Create different student and teacher access codes. Use at least 10 characters for each.
3. Save the recovery key shown at setup. Download it or store it somewhere private; EduGuard cannot email or retrieve it because setup works offline.
4. If a code is forgotten, open **Access codes → Forgot code?**, enter the recovery key, and choose a new code. Resetting a code signs out existing sessions and creates a replacement recovery key.
5. While signed in, use **Access codes → Change access code** to update the code for the active role.

Access codes are stored locally as salted PBKDF2 hashes. A random signing secret is generated for the installation. The credential record is written under `data/access_control.json`; keep the whole local `data` directory when backing up the installation. Removing that record resets first-run setup and invalidates existing sessions. The recovery key can reset either role, so keep it private.

## Development

- Backend: `python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000`
- Frontend: `cd frontend` then `npm run dev`
- Example environment values are in `.env.example`. Authentication codes are managed in the app, not configured in `.env`.

## Portable Windows build

Run `build_exe.bat --no-pause` from the project folder after installing the build dependencies and placing the generator and retrieval models at the paths configured by the build scripts. The script verifies required files in `dist\EduGuard` before reporting success. Ship the entire `dist\EduGuard` folder, not only `EduGuard.exe`.

`update_dist.bat --no-pause` updates frontend assets and runtime models in an existing package. Use the full build after changing backend Python code. Do not run the distribution updater against a package with user data you need to keep; it clears saved web-session data.

## Separate promotion site

`promo-site/` is an independent frontend-only Next.js site for Vercel. In Vercel, import this repository and set the project root directory to `promo-site`. Add the public download/store URLs as documented in [`promo-site/README.md`](promo-site/README.md). It does not use the EduGuard backend. The Windows Drive link can be added when the release link is ready.
