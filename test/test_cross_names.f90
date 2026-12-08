program test_cross_names
 use sklearn_common,only:dp,require
 use sklearn_cross_decomposition,only:pls_regression,pls_canonical,cca,pls_svd
 implicit none
 real(dp)::x(32,14)
 real(dp),allocatable::y(:,:)
 character(512)::arg
 character(32)::mode
 integer::u,c,cases,family,k,scale,rank,outputs,constant,groups=0
 call get_command_argument(1,arg);call get_command_argument(2,mode)
 if(len_trim(arg)==0)then
   call smoke();print *,'cross names native passed';stop
 end if
 if(trim(arg)=='unfitted'.or.trim(arg)=='width')then
   call guard(trim(arg),trim(mode));error stop 'naming guard accepted'
 end if
 open(newunit=u,file=trim(arg),status='old');read(u,*)cases
 do c=1,cases
   read(u,*)family,k,scale,rank,outputs,constant
   if(allocated(y))deallocate(y)
   allocate(y(32,outputs));read(u,*)x;read(u,*)y
   select case(family)
   case(0)
     block
       type(pls_regression)::m,owned
       m%n_components=k;m%scale=scale==1
       m%max_iter=1000;m%tol=1e-9_dp
       if(rank==1)then
         call m%fit(x,y(:,1))
       else
         call m%fit(x,y)
       end if
       call compare(m%get_feature_names_out());call require(size(m%transform(x),2)==k,'names/transform width')
       m%n_components=1;call compare(m%get_feature_names_out());owned=m
       call m%fit(x(:,:5),y(:,1));call compare(owned%get_feature_names_out())
       call compare(m%get_feature_names_out([character(12)::'a','b','c','d','e']))
       call require(size(owned%get_feature_names_out(spread('x',1,14)))==size(owned%x_rotations_,2), &
         'named input changes output width')
     end block
   case(1)
     block
       type(pls_canonical)::m,owned
       m%n_components=k;m%scale=scale==1
       m%max_iter=1000;m%tol=1e-9_dp
       if(rank==1)then
         call m%fit(x,y(:,1))
       else
         call m%fit(x,y)
       end if
       call compare(m%get_feature_names_out());call require(size(m%transform(x),2)==k,'names/transform width')
       m%n_components=1;call compare(m%get_feature_names_out());owned=m
       call m%fit(x(:,:5),y(:,1));call compare(owned%get_feature_names_out())
       call compare(m%get_feature_names_out([character(12)::'a','b','c','d','e']))
       call require(size(owned%get_feature_names_out(spread('x',1,14)))==size(owned%x_rotations_,2), &
         'named input changes output width')
     end block
   case(2)
     block
       type(cca)::m,owned
       m%n_components=k;m%scale=scale==1
       m%max_iter=1000;m%tol=1e-9_dp
       if(rank==1)then
         call m%fit(x,y(:,1))
       else
         call m%fit(x,y)
       end if
       call compare(m%get_feature_names_out());call require(size(m%transform(x),2)==k,'names/transform width')
       m%n_components=1;call compare(m%get_feature_names_out());owned=m
       call m%fit(x(:,:5),y(:,1));call compare(owned%get_feature_names_out())
       call compare(m%get_feature_names_out([character(12)::'a','b','c','d','e']))
       call require(size(owned%get_feature_names_out(spread('x',1,14)))==size(owned%x_rotations_,2), &
         'named input changes output width')
     end block
   case(3)
     block
       type(pls_svd)::m,owned
       m%n_components=k;m%scale=scale==1
       if(rank==1)then
         call m%fit(x,y(:,1))
       else
         call m%fit(x,y)
       end if
       call compare(m%get_feature_names_out());call require(size(m%transform(x),2)==k,'names/transform width')
       m%n_components=1;call compare(m%get_feature_names_out());owned=m
       call m%fit(x(:,:5),y(:,1));call compare(owned%get_feature_names_out())
       call compare(m%get_feature_names_out([character(12)::'a','b','c','d','e']))
       call require(size(owned%get_feature_names_out(spread('x',1,14)))==size(owned%x_rotations_,2), &
         'named input changes output width')
     end block
   end select
 end do
 close(u);print *,'cross names Source passed',cases,groups
contains
 subroutine compare(actual)
   character(*),intent(in)::actual(:)
   character(64),allocatable::expected(:)
   integer::n
   read(u,*)n;allocate(expected(n));read(u,*)expected
   call require(size(actual)==n,'Source feature name count')
   call require(all(actual==expected),'Source feature name mismatch');groups=groups+1
 end subroutine
 subroutine smoke()
   type(pls_regression)::m
   real(dp)::a(4,2),b(4)
   character(:),allocatable::names(:)
   a=reshape([1._dp,2._dp,3._dp,4._dp,2._dp,4._dp,1._dp,5._dp],[4,2]);b=a(:,1)
   m%n_components=1;call m%fit(a,b);names=m%get_feature_names_out()
   call require(size(names)==1.and.names(1)=='plsregression0','feature name smoke')
 end subroutine
 subroutine guard(action,family_arg)
   character(*),intent(in)::action,family_arg
   integer::f
   character(:),allocatable::names(:)
   real(dp)::a(4,2),b(4)
   read(family_arg,*)f
   a=reshape([1._dp,2._dp,3._dp,4._dp,2._dp,4._dp,1._dp,5._dp],[4,2]);b=a(:,1)
   select case(f)
   case(0)
     block
       type(pls_regression)::m
       if(action=='width')then
         m%n_components=1;call m%fit(a,b)
         names=m%get_feature_names_out(['only_one'])
       else
         names=m%get_feature_names_out()
       end if
     end block
   case(1)
     block
       type(pls_canonical)::m
       if(action=='width')then
         m%n_components=1;call m%fit(a,b)
         names=m%get_feature_names_out(['only_one'])
       else
         names=m%get_feature_names_out()
       end if
     end block
   case(2)
     block
       type(cca)::m
       if(action=='width')then
         m%n_components=1;call m%fit(a,b)
         names=m%get_feature_names_out(['only_one'])
       else
         names=m%get_feature_names_out()
       end if
     end block
   case(3)
     block
       type(pls_svd)::m
       if(action=='width')then
         m%n_components=1;call m%fit(a,b)
         names=m%get_feature_names_out(['only_one'])
       else
         names=m%get_feature_names_out()
       end if
     end block
   end select
 end subroutine
end program
