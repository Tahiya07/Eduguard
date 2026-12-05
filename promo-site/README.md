# EduGuard promotion site

This is a standalone, frontend-only Next.js project. It does not depend on the EduGuard API or the main application frontend and can be deployed as its own Vercel project.

## Deploy to Vercel

1. Import this repository as a new Vercel project.
2. Set **Root Directory** to `promo-site`.
3. Keep the framework preset as **Next.js** and deploy.
4. The Windows download buttons link to the EduGuard Google Drive folder configured in `app/page.tsx`. Keep that shared folder link current when replacing the installer.

The current portable `dist/EduGuard/EduGuard.exe` is a small launcher, not the complete application by itself. Upload a complete installer/package that includes the backend, frontend, runtime libraries, and models; the launcher alone will not work on another PC.

Optional platform listing variables:

- `NEXT_PUBLIC_EDUGUARD_MAC_URL`
- `NEXT_PUBLIC_EDUGUARD_ANDROID_URL`
- `NEXT_PUBLIC_EDUGUARD_IOS_URL`

The mobile variables should point to the official Google Play and Apple App Store listings. The mobile cards stay in a coming-soon state until links are configured.

To run locally, use `npm install`, set any desired URLs in `promo-site/.env.local`, then run `npm run dev` from this directory.
