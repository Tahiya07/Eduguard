import AccountAccess from "../account-access";

export default function AccessPage() {
	if (process.env.NEXT_PUBLIC_EDUGUARD_DEMO_MODE !== "0") {
		return <main className="page-wrap fade-in"><section className="glass-card max-w-2xl rounded-[26px] p-6"><p className="eyebrow">Demonstration mode</p><h1 className="section-title mt-3">Access codes are paused</h1><p className="section-copy mt-3">Choose Student or Teacher from the navigation to open a workspace directly. The existing local access-code setup can be restored by setting <code>NEXT_PUBLIC_EDUGUARD_DEMO_MODE=0</code> in the frontend and <code>EDUGUARD_DEMO_MODE=0</code> in the backend.</p></section></main>;
	}
	return <AccountAccess />;
}
