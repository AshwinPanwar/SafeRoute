"use client";

import { useEffect } from "react";
import { Button, Page } from "@/components/ui";

export default function ErrorPage({ error, retry }: { error: unknown; retry: () => void }) {
  useEffect(() => console.error(error), [error]);
  return (
    <Page title="This page stopped working">
      <p className="mb-4">An unexpected error interrupted it. Your saved documents and runs are not affected.</p>
      <Button onClick={() => retry()}>Try again</Button>
    </Page>
  );
}
