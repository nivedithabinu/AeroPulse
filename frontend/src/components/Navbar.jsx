import { NavLink, Link } from "react-router-dom";
import { Activity, LayoutDashboard, Sparkles } from "lucide-react";

const navItems = [
    { to: "/", label: "Product", icon: Sparkles },
    { to: "/copilot", label: "Copilot", icon: Activity },
    { to: "/overview", label: "Overview", icon: LayoutDashboard },
];

export default function Navbar({ health }) {
    const apiOnline = health?.status === "ok";
    return (
    <header className="sticky top-0 z-50 h-16 border-b border-white/[0.07] bg-[#09090d]/85 backdrop-blur-xl">
        <div className="mx-auto flex h-full max-w-[1180px] items-center justify-between px-7">
            <Link to="/" className="flex items-center gap-2.5">
            <span className="grid h-8 w-8 place-items-center rounded-[9px] border border-violet-400/30 bg-violet-500/15 shadow-[0_0_24px_rgba(124,92,255,.18)]">
            <span className="h-3 w-3 rotate-45 rounded-[3px] border border-violet-300" /></span>
            <span className="text-[15px] font-semibold tracking-[-0.02em] text-white">Aero
                <span className="text-[#9b88ff]">Pulse</span>
            </span>
            </Link>
            
            <nav className="flex items-center gap-1 rounded-xl border border-white/[0.08] bg-white/[0.025] p-1">
            {navItems.map(({ to, label, icon: Icon }) => (
                <NavLink key={to} to={to} end={to === "/"} className={({ isActive }) =>
                    `flex h-8 items-center gap-2 rounded-lg px-3 text-[11px] font-medium transition ${
                        isActive ? "border border-violet-400/20 bg-violet-500/10 text-[#b9adff]" : "border border-transparent text-[#777789] hover:text-white"
                }`}>
                    <Icon className="h-3.5 w-3.5" />
                    <span className="hidden sm:inline">{label}</span>
                    </NavLink>
                ))}
            </nav>
            
            <div className="hidden items-center gap-2 text-[10px] md:flex">
                <span className={`flex items-center gap-2 rounded-full border px-3 py-1.5 ${
                    apiOnline ? "border-emerald-400/20 bg-emerald-400/[0.07] text-emerald-300" : "border-white/[0.08] bg-white/[0.025] text-[#777789]"
                }`}>
                    <span className={`h-1.5 w-1.5 rounded-full ${
                        apiOnline ? "bg-emerald-400 shadow-[0_0_8px_#34d399]" : "bg-[#555565]"
                    }`} />{apiOnline ? "Systems online" : "API offline"}</span>
            </div>
            </div>
    </header>
    );
}
