import styled from "styled-components";
import SideMenu from "../../components/SideMenu/sideMenu";
import { Table } from "../../components/Table/Table";

const LayoutContainer = styled.div`
  display: flex;
  min-height: 100vh;
  background-color: var(--primary-black-2);
  color: var(--primary-white-1);
  width: 100vw;
  /* overflow-x: hidden удален - блокирует прокрутку таблиц */
`;

const MainContent = styled.main`
  flex: 1;
  padding: 2rem 3rem;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  background: linear-gradient(
    135deg,
    var(--primary-black-1) 0%,
    var(--primary-black-3) 100%
  );
  min-height: 100vh;
`;

const Title = styled.h1`
  font-size: 3.2rem;
  color: var(--primary-white-1);
  margin-bottom: 2rem;
  font-weight: 600;
  padding-bottom: 1rem;
  border-bottom: 1px solid var(--primary-stroke-1);
`;

const ContentWrapper = styled.div`
  flex: 1;
  display: flex;
  flex-direction: column;
  gap: 2rem;
`;

export function QueryLogPage({ 
  complaints, 
  userInfo, 
  onTabChange, 
  chats, 
  onNewChat, 
  onChatSelect,
  onRenameChat, 
  onDeleteChat,
  onDeleteComplaint,
  onViewComplaint,
  pendingUsersCount = 0,
  newFeedbackCount = 0
}) {
  const handleTabChange = (tab) => {
    if (onTabChange) onTabChange(tab);
  };

  const handleNewChat = () => {
    if (onNewChat) onNewChat();
  };

  const handleChatSelect = (chat) => {
    if (onChatSelect) onChatSelect(chat);
  };

  const handleDeleteComplaint = (complaint) => {
    if (onDeleteComplaint) onDeleteComplaint(complaint);
  };

  const handleViewComplaint = (complaint) => {
    if (onViewComplaint) onViewComplaint(complaint);
  };

  return (
    <LayoutContainer>
      <SideMenu 
        active="queries"
        onTabChange={handleTabChange}
        chats={chats}
        onNewChat={handleNewChat}
        username={userInfo?.username || "Пользователь"}
        userRole={userInfo?.role}
        onChatSelect={handleChatSelect}
        onRenameChat={onRenameChat}
        onDeleteChat={onDeleteChat}
        pendingUsersCount={pendingUsersCount}
        newFeedbackCount={newFeedbackCount}
      />
      
      <MainContent>
        <Title>Журнал жалоб</Title>
        
        <ContentWrapper>
          <Table 
            data={complaints}
            type="complaints"
            onView={handleViewComplaint}
            onDelete={handleDeleteComplaint}
          />
        </ContentWrapper>
      </MainContent>
    </LayoutContainer>
  );
}