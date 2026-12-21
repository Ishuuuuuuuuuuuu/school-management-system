
"use client";

import { useState } from "react";
import {
  LayoutDashboard,
  Users,
  GraduationCap,
  BookOpen,
  ClipboardCheck,
  CalendarDays,
  Wallet,
  BarChart3,
  Library,
  Settings,
  School,
  Search,
  Bell,
  ChevronDown,
  Menu,
  X,
  Sparkles,
  LogOut,
} from "lucide-react";

const navigation = [
  {
    title: "MAIN MENU",
    items: [
      { label: "Dashboard", icon: LayoutDashboard },
      { label: "Students", icon: Users },
      { label: "Teachers", icon: GraduationCap },
      { label: "Classes", icon: BookOpen },
      { label: "Attendance", icon: ClipboardCheck },
      { label: "Timetable", icon: CalendarDays },
    ],
  },
  {
    title: "ACADEMIC & FINANCE",
    items: [
      { label: "Examinations", icon: ClipboardCheck },
      { label: "Fees & Payments", icon: Wallet },
      { label: "Library", icon: Library },
      { label: "Reports", icon: BarChart3 },
    ],
  },
];

export default function DashboardShell({
  children,
}: {
  children: React.ReactNode;
}) {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  return (
    <div className="dashboard-layout">
      {mobileMenuOpen && (
        <button
          className="sidebar-overlay"
          aria-label="Close navigation menu"
          onClick={() => setMobileMenuOpen(false)}
        />
      )}

      <aside className={`sidebar ${mobileMenuOpen ? "sidebar-open" : ""}`}>
        <div className="sidebar-brand">
          <div className="brand-icon">
            <School size={25} strokeWidth={2.2} />
          </div>
          <div className="brand-text">
            <span className="brand-name">EduNex</span>
            <span className="brand-caption">SCHOOL MANAGEMENT</span>
          </div>
          <button
            className="mobile-close"
            onClick={() => setMobileMenuOpen(false)}
            aria-label="Close menu"
          >
            <X size={21} />
          </button>
        </div>

        <div className="school-profile">
          <div className="school-avatar">ES</div>
          <div className="school-info">
            <strong>Excellence School</strong>
            <span>Administrator</span>
          </div>
          <ChevronDown size={16} className="school-chevron" />
        </div>

        <nav className="sidebar-navigation">
          {navigation.map((group) => (
            <div className="nav-group" key={group.title}>
              <p className="nav-group-title">{group.title}</p>
              {group.items.map((item) => {
                const Icon = item.icon;
                const active = item.label === "Dashboard";

                return (
                  <a
                    href="#"
                    key={item.label}
                    className={`nav-link ${active ? "nav-link-active" : ""}`}
                    onClick={() => setMobileMenuOpen(false)}
                  >
                    <Icon size={19} strokeWidth={1.8} />
                    <span>{item.label}</span>
                  </a>
                );
              })}
            </div>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="ai-sidebar-card">
            <div className="ai-sidebar-icon">
              <Sparkles size={19} />
            </div>
            <strong>AI Insights</strong>
            <p>Discover smarter insights about your school.</p>
            <a href="#">Explore analytics <span>→</span></a>
          </div>

          <a href="#" className="nav-link">
            <Settings size={19} strokeWidth={1.8} />
            <span>Settings</span>
          </a>

          <div className="sidebar-user">
            <div className="user-avatar">AD</div>
            <div className="sidebar-user-info">
              <strong>Admin User</strong>
              <span>Administrator</span>
            </div>
            <LogOut size={17} className="logout-icon" />
          </div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button
              className="mobile-menu-button"
              onClick={() => setMobileMenuOpen(true)}
              aria-label="Open navigation menu"
            >
              <Menu size={23} />
            </button>
            <div>
              <p className="topbar-eyebrow">SCHOOL MANAGEMENT / OVERVIEW</p>
              <h1 className="topbar-title">Dashboard</h1>
            </div>
          </div>

          <div className="topbar-actions">
            <label className="search-box">
              <Search size={18} />
              <input type="search" placeholder="Search anything..." />
              <kbd>⌘ K</kbd>
            </label>

            <button className="notification-button" aria-label="Notifications">
              <Bell size={20} />
              <span className="notification-dot" />
            </button>

            <div className="topbar-divider" />

            <button className="topbar-profile">
              <div className="profile-avatar">AD</div>
              <div className="profile-details">
                <strong>Admin User</strong>
                <span>Super Admin</span>
              </div>
              <ChevronDown size={16} />
            </button>
          </div>
        </header>

        <section className="dashboard-content">{children}</section>
      </main>
    </div>
  );
}
