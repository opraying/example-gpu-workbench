import { mount } from "verx";
import { Router } from "verx/navigation";
import { routes } from "virtual:holt-routes";

mount(() => <Router routes={routes} />);
