{# ============================================================
   工具说明片段
   枚举所有可用工具，格式化为清晰的列表
   变量: tools_list (字典列表，每项含 name 和 description)
   ============================================================ #}
## Available Tools

You have access to the following tools:

{% for tool in tools_list %}
- **{{tool.name}}**: {{tool.description}}
{% endfor %}

Use these tools to take action. Always prefer tool calls over describing actions.
