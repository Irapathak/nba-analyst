import { NextResponse } from "next/server";
import { backendFetch } from "@/lib/api";

export const dynamic = "force-dynamic";

export async function GET() {
  try {
    const res = await backendFetch("/games?limit=8");
    const data = await res.json();
    return NextResponse.json(data, { status: res.status });
  } catch (err) {
    return NextResponse.json(
      { detail: `Could not reach the API: ${(err as Error).message}` },
      { status: 502 },
    );
  }
}
