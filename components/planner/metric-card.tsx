import { Badge } from "@/components/ui/badge";
import { Card, CardContent } from "@/components/ui/card";
import { cn } from "@/lib/utils";

interface MetricCardProps {
  label: string;
  value: string;
  hint: string;
  tone?: "default" | "good" | "warn";
}

export function MetricCard({ label, value, hint, tone = "default" }: MetricCardProps) {
  return (
    <Card className="min-h-[112px]">
      <CardContent className="flex h-full flex-col justify-between gap-3 p-4">
        <div className="flex items-center justify-between gap-2">
          <span className="text-xs font-medium text-muted-foreground">{label}</span>
          <Badge
            className={cn(
              tone === "good" && "border-emerald-200 bg-emerald-50 text-emerald-700",
              tone === "warn" && "border-amber-200 bg-amber-50 text-amber-700"
            )}
          >
            optimistic
          </Badge>
        </div>
        <div>
          <div className="text-2xl font-semibold tracking-normal">{value}</div>
          <p className="mt-1 text-xs leading-5 text-muted-foreground">{hint}</p>
        </div>
      </CardContent>
    </Card>
  );
}
