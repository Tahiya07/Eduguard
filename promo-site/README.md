# EduGuard promotion site

This is a standalone, frontend-only Next.js project. It does not depend on the EduGuard API or the main application frontend and can be deployed as its own Vercel project.

## Deploy to Vercel

1. Import this repository as a new Vercel project.
2. Set **Root Directory** to `promo-site`.
3. Keep the framework preset as **Next.js** and deploy.
4. In the Vercel project, create a **public Vercel Blob** store and upload the finished Windows installer (`EduGuard-Setup.exe`). Copy its public Blob URL.
5. Add `NEXT_PUBLIC_EDUGUARD_DOWNLOAD_URL` to the Vercel project's environment variables with that Blob URL, then redeploy. The site's Windows download button points directly to the Blob file and forces a download.

The installer is delivered from Vercel Blob, not bundled into the website deployment. Vercel's deployment source-file limit is much smaller than a multi-gigabyte installer; Blob supports large files and recommends multipart uploads above 100 MB. Large downloads may use paid storage and transfer, so check the current Blob usage and pricing before sharing the link. [Blob file size and pricing details](https://vercel.com/docs/vercel-blob/usage-and-pricing).

The current portable `dist/EduGuard/EduGuard.exe` is a small launcher, not the complete application by itself. Upload a complete installer/package that includes the backend, frontend, runtime libraries, and models; the launcher alone will not work on another PC.

Optional platform listing variables:

- `NEXT_PUBLIC_EDUGUARD_MAC_URL`
- `NEXT_PUBLIC_EDUGUARD_ANDROID_URL`
- `NEXT_PUBLIC_EDUGUARD_IOS_URL`

The mobile variables should point to the official Google Play and Apple App Store listings. The mobile cards stay in a coming-soon state until links are configured. The Windows button stays disabled until its Vercel Blob download URL is configured.

To run locally, use `npm install`, set any desired URLs in `promo-site/.env.local`, then run `npm run dev` from this directory.
