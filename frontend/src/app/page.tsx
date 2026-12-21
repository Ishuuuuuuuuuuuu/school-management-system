
import DashboardShell from "@/components/layout/dashboard-shell";
import DashboardOverview from "@/components/dashboard/dashboard-overview";

export default function Home() {
  return (
    <DashboardShell>
      <DashboardOverview />
    </DashboardShell>
  );
}
