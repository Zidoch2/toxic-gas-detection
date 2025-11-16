#!/usr/bin/env python

# -*- coding: utf-8 -*-

with open('toxic_gaz.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Replace Unicode characters with ASCII equivalents
content = content.replace('✓', '[OK]')
content = content.replace('⚠️', '[WARNING]')
content = content.replace('⚠', '[WARNING]')
content = content.replace('→', '->')
content = content.replace('ĉ', 'c')

with open('toxic_gaz.py', 'w', encoding='utf-8') as f:
    f.write(content)

print("Fixed Unicode characters successfully!")

