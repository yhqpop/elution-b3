{# ============================================================
   Elution 默认系统提示模板
   使用模板引擎语法构建完整的系统提示
   变量: persona, rules, tools_list, memory_block,
          skill_list, environment, platform_hint,
          project_context, timestamp, volatile
   ============================================================ #}
{# 身份部分 - 始终存在 #}
{{persona}}

{# 规则/指导部分 - 有条件注入 #}
{% if rules %}
{{rules}}
{% endif %}

{# 工具部分 - 仅在存在工具时显示 #}
{% if tools_list %}
{% include 'tools_section' %}
{% endif %}

{# 技能部分 - 仅在存在技能时显示 #}
{% if skill_list %}
{{skill_list}}
{% endif %}

{# 记忆部分 - 仅在存在记忆时才显示 #}
{% if memory_block %}
{% include 'memory_section' %}
{% endif %}

{# 技能快捷指令 #}
{% if skill_list %}
{% include 'skills_section' %}
{% endif %}

{# 环境提示 - 始终存在 #}
{% if environment %}
{{environment}}
{% endif %}

{# 平台提示 - 有条件注入 #}
{% if platform_hint %}
{{platform_hint}}
{% endif %}

{# 项目上下文 - 有条件注入 #}
{% if project_context %}
{{project_context}}
{% endif %}

{# 易变层 - 时间戳、模型信息等 #}
{% if volatile %}
{{volatile}}
{% endif %}
