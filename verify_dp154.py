import unittest
from broutegpt_agent.mcp_bridge import MCPRegistry, StdioMCPClient


class TestMCPBridgeWave2(unittest.TestCase):
    def test_client_health_and_registry_methods(self):
        client = StdioMCPClient(server_name="demo", command="python3", args=["-c", "pass"])
        self.assertFalse(client.is_alive())
        hc = client.health_check()
        self.assertFalse(hc["alive"])

        reg = MCPRegistry(project_dir=".")
        self.assertIsInstance(reg.health_check(), dict)
        self.assertFalse(reg.reconnect_server("nonexistent_server"))


if __name__ == "__main__":
    unittest.main()

