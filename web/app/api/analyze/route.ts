import { NextRequest, NextResponse } from "next/server";
import { backendFetch } from "@/lib/api";

export const dynamic = "force-dynamic";

export async function POST(req: NextRequest) {
  try {
    const body = await req.json();
    const res = await backendFetch("/analyze", {
      method: "POST",
      body: JSON.stringify(body),
    });
    const data = await res.json();
    return NextResponse.json(data, { status: res.status });
  } catch (err) {
    return NextResponse.json(
      { detail: `Could not reach the analysis API: ${(err as Error).message}` },
      { status: 502 },
    );
  }
}
