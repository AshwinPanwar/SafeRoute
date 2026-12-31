import type { Metadata } from "next";
import { Runs } from "@/components/runs";

export const metadata: Metadata = { title: "Agent runs" };

export default function Page() {
  return <Runs />;
}
