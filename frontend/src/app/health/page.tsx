import type { Metadata } from "next";
import { Health } from "@/components/health";

export const metadata: Metadata = { title: "Health and cost" };

export default function Page() {
  return <Health />;
}
