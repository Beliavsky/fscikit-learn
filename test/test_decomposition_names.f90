program test_decomposition_names
 use sklearn_common,only:dp,require
 use sklearn_decomposition,only:pca,incremental_pca,truncated_svd
 use sklearn_sparse,only:csr_from_dense
 implicit none
 real(dp),allocatable::x(:,:),z(:,:)
 character(80)::inputs(12)
 character(512)::arg
 character(32)::action
 integer::u,c,cases,f,k,storage,route,w,b,mode,n,i,groups=0
 call get_command_argument(1,arg);call get_command_argument(2,action)
 if(len_trim(arg)==0)then
  block
   type(pca)::m
   character(:),allocatable::names(:)
   m%n_components=1;call m%fit(reshape([1._dp,2._dp,3._dp,2._dp,1._dp,5._dp],[3,2]))
   names=m%get_feature_names_out();call require(size(names)==1.and.names(1)=='pca0','PCA names smoke')
  end block
  print *,'decomposition names native passed';stop
 end if
 if(trim(arg)=='unfitted'.or.trim(arg)=='width')then
  read(action,*)f;call guard(trim(arg),f);error stop 'naming guard accepted'
 end if
 open(newunit=u,file=trim(arg),status='old');read(u,*)cases
 do c=1,cases
  read(u,*)f,k,storage,route,w,b,mode,n
  if(allocated(x))deallocate(x)
  allocate(x(n,12));read(u,*)x
  do i=1,12
   read(u,'(a)')inputs(i)
  end do
  select case(f)
  case(0)
   block
    type(pca)::m,owned
    m%n_components=k;m%whiten=w==1
    if(k==0)m%dimension_mode='zero'
    select case(route)
    case(0);m%svd_solver='full'
    case(1);m%svd_solver='randomized'
    case(2);m%svd_solver='arpack'
    case(3);m%svd_solver='covariance_eigh'
    end select
    if(storage==0)then
     call m%fit(x)
    else
     call m%fit(csr_from_dense(x))
    end if
    call compare(m%get_feature_names_out());call compare(m%get_feature_names_out(inputs))
    z=m%transform(x);call require(size(z,2)==size(m%get_feature_names_out()),'PCA names/transform width')
    m%n_components=1;call compare(m%get_feature_names_out());owned=m;m%dimension_mode='count'
    if(storage==0)then
     call m%fit(x(:,:5))
    else
     call m%fit(csr_from_dense(x(:,:5)))
    end if
    call compare(owned%get_feature_names_out());call compare(owned%get_feature_names_out(inputs))
    call compare(m%get_feature_names_out(inputs(:5)))
   end block
  case(1)
   block
    type(incremental_pca)::m,owned
    m%n_components=k;m%batch_size=b;m%whiten=w==1
    if(mode==1)then
     do i=1,n,b
      call m%partial_fit(x(i:min(n,i+b-1),:))
     end do
    else if(storage==0)then
     call m%fit(x)
    else
     call m%fit(csr_from_dense(x))
    end if
    call compare(m%get_feature_names_out());call compare(m%get_feature_names_out(inputs))
    z=m%transform(x);call require(size(z,2)==size(m%get_feature_names_out()),'IPCA names/transform width')
    m%n_components=1;call compare(m%get_feature_names_out());owned=m
    if(storage==0)then
     call m%fit(x(:,:5))
    else
     call m%fit(csr_from_dense(x(:,:5)))
    end if
    call compare(owned%get_feature_names_out());call compare(owned%get_feature_names_out(inputs))
    call compare(m%get_feature_names_out(inputs(:5)))
   end block
  case(2)
   block
    type(truncated_svd)::m,owned
    m%n_components=k;m%algorithm='randomized'
    if(route==1)m%algorithm='arpack'
    if(storage==0)then
     call m%fit(x)
    else
     call m%fit(csr_from_dense(x))
    end if
    call compare(m%get_feature_names_out());call compare(m%get_feature_names_out(inputs))
    z=m%transform(x);call require(size(z,2)==size(m%get_feature_names_out()),'SVD names/transform width')
    m%n_components=1;call compare(m%get_feature_names_out());owned=m
    if(storage==0)then
     call m%fit(x(:,:5))
    else
     call m%fit(csr_from_dense(x(:,:5)))
    end if
    call compare(owned%get_feature_names_out());call compare(owned%get_feature_names_out(inputs))
    call compare(m%get_feature_names_out(inputs(:5)))
   end block
  end select
 end do
 close(u);print *,'decomposition names Source passed',cases,groups
contains
 subroutine compare(actual)
  character(*),intent(in)::actual(:)
  character(160),allocatable::expected(:)
  integer::n,j
  read(u,*)n;allocate(expected(n))
  do j=1,n
   read(u,'(a)')expected(j)
  end do
  call require(size(actual)==n,'Source decomposition name count')
  call require(all(actual==expected),'Source decomposition name value');groups=groups+1
 end subroutine
 subroutine guard(action,family)
  character(*),intent(in)::action
  integer,intent(in)::family
  real(dp)::a(3,2)
  character(:),allocatable::names(:)
  a=reshape([1._dp,2._dp,3._dp,2._dp,1._dp,5._dp],[3,2])
  select case(family)
  case(0)
   block
    type(pca)::m
    if(action=='width')call m%fit(a)
    if(action=='width')then
     names=m%get_feature_names_out(['bad'])
    else
     names=m%get_feature_names_out()
    end if
   end block
  case(1)
   block
    type(incremental_pca)::m
    if(action=='width')call m%fit(a)
    if(action=='width')then
     names=m%get_feature_names_out(['bad'])
    else
     names=m%get_feature_names_out()
    end if
   end block
  case(2)
   block
    type(truncated_svd)::m
    if(action=='width')call m%fit(a)
    if(action=='width')then
     names=m%get_feature_names_out(['bad'])
    else
     names=m%get_feature_names_out()
    end if
   end block
  end select
 end subroutine
end program
