# EduGuard distribution

The promotion and download frontend is a separate project at [`promo-site`](../promo-site/README.md). It is independent from the EduGuard app and API and is intended to be deployed as its own Vercel project.

Set the Vercel project root directory to `promo-site`. Add `NEXT_PUBLIC_EDUGUARD_DRIVE_URL` to its environment variables when the Windows Google Drive download link is available, then redeploy. Optional listing links are `NEXT_PUBLIC_EDUGUARD_MAC_URL`, `NEXT_PUBLIC_EDUGUARD_ANDROID_URL`, and `NEXT_PUBLIC_EDUGUARD_IOS_URL`.

The current desktop build process creates the Windows portable distribution with local models. There are not yet native macOS, Android, or iOS packages in this repository. Each platform needs its own app and release flow; the promo site only presents the downloads once those are ready.
