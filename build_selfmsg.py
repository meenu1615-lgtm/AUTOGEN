from autogen_agentchat.messages import TextMessage
my_message = TextMessage(content ="Hello agent!", source = "user")
print ("who said it:",my_message.source)
print("what was said",my_message.content)