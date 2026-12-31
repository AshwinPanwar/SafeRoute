import type { Metadata } from "next";
import { RetrievalInspector } from "@/components/retrieval";

export const metadata: Metadata = { title: "Retrieval inspector" };

export default function Page() {
  return <RetrievalInspector />;
}
