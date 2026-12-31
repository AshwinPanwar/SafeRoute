import type { Metadata } from "next";
import { RunDetail } from "@/components/run-detail";

export const metadata: Metadata = { title: "Agent run" };

export default async function Page({ params }: PageProps<"/runs/[id]">) {
  const { id } = await params;
  return <RunDetail key={id} id={id} />;
}
