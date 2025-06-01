import Navbar from "@/components/navigation/navbar";
import Image from "next/image";
import Discrepancies from "./pages/Discrepancies";
import Dashboard from "./pages/Dashboard";
import AiPicks from "./pages/AIPicks";

export default function Home() {
  return (
    <>
    <Navbar/>
    <AiPicks/>
    </>
  );
}
