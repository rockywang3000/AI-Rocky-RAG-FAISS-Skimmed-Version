import boto3
import os
from dotenv import load_dotenv
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
from typing import List, Optional


class SESEmailSender:
    """AWS SES 邮件发送类"""
    
    def __init__(self, ses_client):
        self.ses_client = ses_client
    
    def send_simple_email(self, sender: str, recipients: List[str], subject: str, 
                         body_text: str, body_html: Optional[str] = None) -> dict:
        """
        发送简单邮件
        
        参数:
            sender: 发件人邮箱地址 (必须在SES中验证)
            recipients: 收件人邮箱地址列表
            subject: 邮件主题
            body_text: 纯文本内容
            body_html: HTML内容 (可选)
        
        返回:
            dict: SES API响应
        """
        try:
            message = {
                'Subject': {'Data': subject, 'Charset': 'UTF-8'},
                'Body': {'Text': {'Data': body_text, 'Charset': 'UTF-8'}}
            }
            
            if body_html:
                message['Body']['Html'] = {'Data': body_html, 'Charset': 'UTF-8'}
            
            response = self.ses_client.send_email(
                Source=sender,
                Destination={'ToAddresses': recipients},
                Message=message
            )
            
            print(f"✅ 邮件发送成功! 消息ID: {response['MessageId']}")
            return response
            
        except Exception as e:
            print(f"❌ 邮件发送失败: {str(e)}")
            raise
    
    def send_email_with_attachment(self, sender: str, recipients: List[str], 
                                  subject: str, body_text: str, 
                                  body_html: Optional[str] = None,
                                  attachment_path: Optional[str] = None) -> dict:
        """
        发送带附件的邮件
        
        参数:
            sender: 发件人邮箱地址
            recipients: 收件人邮箱地址列表
            subject: 邮件主题
            body_text: 纯文本内容
            body_html: HTML内容 (可选)
            attachment_path: 附件文件路径 (可选)
        
        返回:
            dict: SES API响应
        """
        try:
            # 创建多部分消息
            msg = MIMEMultipart('alternative')
            msg['Subject'] = subject
            msg['From'] = sender
            msg['To'] = ', '.join(recipients)
            
            # 添加文本部分
            text_part = MIMEText(body_text, 'plain', 'utf-8')
            msg.attach(text_part)
            
            # 添加HTML部分
            if body_html:
                html_part = MIMEText(body_html, 'html', 'utf-8')
                msg.attach(html_part)
            
            # 添加附件
            if attachment_path and os.path.exists(attachment_path):
                with open(attachment_path, "rb") as attachment:
                    part = MIMEBase('application', 'octet-stream')
                    part.set_payload(attachment.read())
                
                encoders.encode_base64(part)
                part.add_header(
                    'Content-Disposition',
                    f'attachment; filename= {os.path.basename(attachment_path)}'
                )
                msg.attach(part)
            
            # 发送原始邮件
            response = self.ses_client.send_raw_email(
                Source=sender,
                Destinations=recipients,
                RawMessage={'Data': msg.as_string()}
            )
            
            print(f"✅ 带附件的邮件发送成功! 消息ID: {response['MessageId']}")
            return response
            
        except Exception as e:
            print(f"❌ 带附件的邮件发送失败: {str(e)}")
            raise






