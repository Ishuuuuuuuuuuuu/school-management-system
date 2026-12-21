
"use client";

import {
  Users,
  GraduationCap,
  BookOpen,
  ClipboardCheck,
  TrendingUp,
  TrendingDown,
  MoreHorizontal,
  CalendarDays,
  ArrowUpRight,
} from "lucide-react";

import {
  ResponsiveContainer,
  AreaChart,
  Area,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
  BarChart,
  Bar,
  PieChart,
  Pie,
  Cell,
} from "recharts";

const statistics = [
  {
    title: "Total Students",
    value: "50,000",
    change: "+12.5%",
    description: "vs. last academic year",
    icon: Users,
    color: "purple",
    positive: true,
  },
  {
    title: "Total Teachers",
    value: "1,250",
    change: "+8.2%",
    description: "vs. last academic year",
    icon: GraduationCap,
    color: "blue",
    positive: true,
  },
  {
    title: "Total Classes",
    value: "120",
    change: "+4.6%",
    description: "vs. last academic year",
    icon: BookOpen,
    color: "orange",
    positive: true,
  },
  {
    title: "Attendance Rate",
    value: "94.8%",
    change: "-1.2%",
    description: "vs. previous month",
    icon: ClipboardCheck,
    color: "green",
    positive: false,
  },
];

const enrollmentData = [
  { month: "Jan", students: 3200 },
  { month: "Feb", students: 3500 },
  { month: "Mar", students: 3800 },
  { month: "Apr", students: 3600 },
  { month: "May", students: 4200 },
  { month: "Jun", students: 4500 },
  { month: "Jul", students: 4300 },
  { month: "Aug", students: 4800 },
  { month: "Sep", students: 5100 },
  { month: "Oct", students: 4900 },
  { month: "Nov", students: 5400 },
  { month: "Dec", students: 5700 },
];

const attendanceData = [
  { day: "Mon", present: 92, absent: 8 },
  { day: "Tue", present: 95, absent: 5 },
  { day: "Wed", present: 91, absent: 9 },
  { day: "Thu", present: 96, absent: 4 },
  { day: "Fri", present: 94, absent: 6 },
  { day: "Sat", present: 89, absent: 11 },
];

const performanceData = [
  { subject: "English", score: 85 },
  { subject: "Mathematics", score: 78 },
  { subject: "Science", score: 89 },
  { subject: "ICT", score: 92 },
  { subject: "Social Studies", score: 82 },
];

const studentDistribution = [
  { name: "Primary", value: 35, color: "#8068e8" },
  { name: "Secondary", value: 40, color: "#47a5e8" },
  { name: "Higher Secondary", value: 25, color: "#f2a65a" },
];

const activities = [
  {
    initials: "SR",
    name: "Sarah Rahman",
    action: "was enrolled in Grade 8",
    time: "10 minutes ago",
    color: "purple",
  },
  {
    initials: "AK",
    name: "Ahmed Karim",
    action: "submitted examination results",
    time: "35 minutes ago",
    color: "blue",
  },
  {
    initials: "NM",
    name: "Nusrat Mahmud",
    action: "recorded class attendance",
    time: "1 hour ago",
    color: "orange",
  },
  {
    initials: "TH",
    name: "Tanvir Hasan",
    action: "completed fee payment",
    time: "2 hours ago",
    color: "green",
  },
];

export default function DashboardOverview() {
  return (
    <div className="dashboard-overview">
      <div className="page-heading">
        <div>
          <h2>Welcome back, Admin! 👋</h2>
          <p>Here&apos;s what&apos;s happening at your school today.</p>
        </div>

        <div className="date-label">
          <CalendarDays size={14} />
          Academic Year 2026–2027
        </div>
      </div>

      <div className="stats-grid">
        {statistics.map((stat) => {
          const Icon = stat.icon;

          return (
            <div className="stat-card" key={stat.title}>
              <div className="stat-card-top">
                <div className={`stat-icon ${stat.color}`}>
                  <Icon size={21} strokeWidth={1.9} />
                </div>
                <button
                  className="more-button"
                  aria-label={`More options for ${stat.title}`}
                >
                  <MoreHorizontal size={19} />
                </button>
              </div>

              <p className="stat-title">{stat.title}</p>
              <h3 className="stat-value">{stat.value}</h3>

              <div className="stat-footer">
                <span
                  className={`stat-change ${
                    stat.positive ? "positive" : "negative"
                  }`}
                >
                  {stat.positive ? (
                    <TrendingUp size={13} />
                  ) : (
                    <TrendingDown size={13} />
                  )}
                  {stat.change}
                </span>
                <span className="stat-description">{stat.description}</span>
              </div>
            </div>
          );
        })}
      </div>

      <div className="charts-grid">
        <section className="dashboard-card enrollment-card">
          <div className="card-heading">
            <div>
              <h3>Student Enrollment</h3>
              <p>Student enrollment throughout the year</p>
            </div>
            <button className="chart-filter">This Year <span>⌄</span></button>
          </div>

          <div className="chart-summary">
            <strong>50,000</strong>
            <span className="chart-growth">
              <TrendingUp size={13} /> 12.5%
            </span>
          </div>

          <div className="chart-container enrollment-chart">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={enrollmentData}>
                <defs>
                  <linearGradient id="enrollmentFill" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#8068e8" stopOpacity={0.25} />
                    <stop offset="95%" stopColor="#8068e8" stopOpacity={0.01} />
                  </linearGradient>
                </defs>
                <CartesianGrid stroke="#eeeeF5" strokeDasharray="4 4" vertical={false} />
                <XAxis dataKey="month" axisLine={false} tickLine={false} tick={{ fill: "#999bad", fontSize: 11 }} />
                <YAxis axisLine={false} tickLine={false} tick={{ fill: "#999bad", fontSize: 11 }} />
                <Tooltip />
                <Area
                  type="monotone"
                  dataKey="students"
                  stroke="#8068e8"
                  strokeWidth={2.5}
                  fill="url(#enrollmentFill)"
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="dashboard-card attendance-card">
          <div className="card-heading">
            <div>
              <h3>Attendance Overview</h3>
              <p>Weekly student attendance</p>
            </div>
            <button className="more-button" aria-label="Attendance options">
              <MoreHorizontal size={19} />
            </button>
          </div>

          <div className="attendance-highlight">
            <strong>94.8%</strong>
            <span>Average attendance</span>
          </div>

          <div className="chart-container attendance-chart">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={attendanceData} barGap={5}>
                <CartesianGrid stroke="#eeeeF5" strokeDasharray="4 4" vertical={false} />
                <XAxis dataKey="day" axisLine={false} tickLine={false} tick={{ fill: "#999bad", fontSize: 10 }} />
                <YAxis domain={[0, 100]} axisLine={false} tickLine={false} tick={{ fill: "#999bad", fontSize: 10 }} />
                <Tooltip />
                <Bar dataKey="present" name="Present" fill="#8068e8" radius={[5, 5, 0, 0]} />
                <Bar dataKey="absent" name="Absent" fill="#f3b1bd" radius={[5, 5, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="dashboard-card performance-card">
          <div className="card-heading">
            <div>
              <h3>Academic Performance</h3>
              <p>Average scores by subject</p>
            </div>
            <button className="chart-filter">Term 1 <span>⌄</span></button>
          </div>

          <div className="chart-container performance-chart">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={performanceData} layout="vertical" margin={{ left: 10, right: 20 }}>
                <CartesianGrid stroke="#eeeeF5" strokeDasharray="4 4" horizontal={false} />
                <XAxis type="number" domain={[0, 100]} axisLine={false} tickLine={false} tick={{ fill: "#999bad", fontSize: 10 }} />
                <YAxis dataKey="subject" type="category" width={100} axisLine={false} tickLine={false} tick={{ fill: "#77798e", fontSize: 10 }} />
                <Tooltip />
                <Bar dataKey="score" name="Average score" fill="#47a5e8" radius={[0, 5, 5, 0]} barSize={17} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="dashboard-card distribution-card">
          <div className="card-heading">
            <div>
              <h3>Student Distribution</h3>
              <p>Students by education level</p>
            </div>
            <button className="more-button" aria-label="Distribution options">
              <MoreHorizontal size={19} />
            </button>
          </div>

          <div className="distribution-body">
            <div className="distribution-chart">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={studentDistribution}
                    dataKey="value"
                    nameKey="name"
                    innerRadius={54}
                    outerRadius={78}
                    paddingAngle={4}
                    stroke="none"
                  >
                    {studentDistribution.map((item) => (
                      <Cell key={item.name} fill={item.color} />
                    ))}
                  </Pie>
                  <Tooltip />
                </PieChart>
              </ResponsiveContainer>
              <div className="distribution-total">
                <strong>50K</strong>
                <span>Students</span>
              </div>
            </div>

            <div className="distribution-legend">
              {studentDistribution.map((item) => (
                <div className="legend-item" key={item.name}>
                  <span className="legend-dot" style={{ background: item.color }} />
                  <span>{item.name}</span>
                  <strong>{item.value}%</strong>
                </div>
              ))}
            </div>
          </div>
        </section>
      </div>

      <section className="dashboard-card activity-card">
        <div className="card-heading">
          <div>
            <h3>Recent Activities</h3>
            <p>Latest updates from your school</p>
          </div>
          <button className="view-all-button">
            View all <ArrowUpRight size={14} />
          </button>
        </div>

        <div className="activity-list">
          {activities.map((activity) => (
            <div className="activity-item" key={activity.name}>
              <div className={`activity-avatar ${activity.color}`}>
                {activity.initials}
              </div>
              <div className="activity-description">
                <p><strong>{activity.name}</strong> {activity.action}</p>
                <span>{activity.time}</span>
              </div>
              <span className="activity-status">Completed</span>
            </div>
          ))}
        </div>
      </section>

      <p className="demo-data-note">
        Demonstration data for interface development. Not live school records.
      </p>
    </div>
  );
}
