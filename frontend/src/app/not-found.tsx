import Link from "next/link";
import { Page } from "@/components/ui";

export default function NotFound() {
  return (
    <Page title="Page not found">
      <p>
        There is nothing at this address.{" "}
        <Link href="/" className="text-accent underline">
          Go to chat
        </Link>
      </p>
    </Page>
  );
}
