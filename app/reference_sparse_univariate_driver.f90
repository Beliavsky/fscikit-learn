program reference_sparse_univariate_driver
 use sklearn_common,only:dp
 use sklearn_univariate_selection
 use sklearn_csc,only:csc_matrix,csc_from_csr
 use sklearn_sparse,only:csr_matrix
 use sklearn_feature_extraction,only:feature_string
 implicit none
 class(generic_univariate_select),allocatable::model
 type(csc_matrix)::q,back
 type(csr_matrix)::rows,z
 type(feature_string),allocatable::names(:),supplied(:)
 real(dp),allocatable::dense(:,:),selected(:,:),restored(:,:),scores(:),pvalues(:)
 logical,allocatable::mask(:)
 integer::u,v,kind,query,action,mode,names_mode,p,j,ns
 integer,allocatable::before(:),after(:)
 real(dp)::control,qcontrol
 character(1024)::path
 character(32)::text
 character(16),parameter::modes(5)=[character(16)::'percentile','fpr','fdr','fwe','k_best']
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 call get_command_argument(2,path);open(newunit=v,file=trim(path),status='replace')
 read(u,*)kind,query,action,mode,names_mode,p;read(u,*)control,qcontrol
 allocate(scores(p),pvalues(p));read(u,*)scores;read(u,*)pvalues;call read_csc(q)
 select case(kind)
 case(0);allocate(select_percentile::model)
 case(1);allocate(select_fpr::model)
 case(2);allocate(select_fdr::model)
 case(3);allocate(select_fwe::model)
 case(4);allocate(generic_univariate_select::model)
 end select
 model%mode=modes(mode+1);model%percentile=control;model%alpha=control;model%param=control
 call random_seed(size=ns);allocate(before(ns),after(ns));call random_seed(get=before)
 if(query==1)then
  rows%n_rows=q%n_rows;rows%n_cols=q%n_cols;rows%indptr=q%indptr;rows%indices=q%indices;rows%data=q%data
 end if
 if(action==1)z=model%transform(q)
 call model%fit_scores(scores,pvalues)
 write(v,*)'BEGIN',1
 call emit('scores',model%scores_);call emit('pvalues',model%pvalues_);call emit('metadata',real([model%n_features_in_],dp))
 mask=model%get_support();call emit('fit_support',merge(1._dp,0._dp,mask))
 model%percentile=qcontrol;model%alpha=qcontrol;model%param=qcontrol
 mask=model%get_support();call emit('support',merge(1._dp,0._dp,mask));call emit('indices',real(model%get_support_indices(),dp))
 if(names_mode==0)then
  names=model%get_feature_names_out()
 else
  allocate(supplied(p-merge(1,0,names_mode==2)))
  do j=1,size(supplied);write(text,'(a,i0)')'v',j-1;supplied(j)%text=trim(text);end do
  names=model%get_feature_names_out(supplied)
 end if
 call emit_names(names)
 if(action==2)then
  select case(query)
  case(0);dense=q%to_dense();restored=model%inverse_transform(dense);call emit_dense('inverse',restored)
  case(1);back=model%inverse_transform(rows);call emit_csc('inverse',back)
  case(2);back=model%inverse_transform(q);call emit_csc('inverse',back)
  end select
 else if(query==0)then
  dense=q%to_dense();selected=model%transform(dense);call emit_dense('result',selected)
  if(any(mask))then
   restored=model%inverse_transform(selected);call emit_dense('inverse',restored)
  end if
 else
  if(query==1)then
   z=model%transform(rows)
  else
   z=model%transform(q)
  end if
  call emit_csr('result',z)
  if(any(mask))then
   back=model%inverse_transform(z);call emit_csc('inverse',back)
  end if
 end if
 call emit_csc('query',q)
 call random_seed(get=after);call emit('preserved',real([merge(1,0,all(before==after))],dp))
 write(v,*)'END',1
contains
 subroutine emit_names(names)
  type(feature_string),intent(in)::names(:)
  real(dp),allocatable::codes(:)
  integer::i,j,n,k
  n=0
  do i=1,size(names);n=n+len(names(i)%text)+1;end do
  allocate(codes(n));k=0
  do i=1,size(names)
   do j=1,len(names(i)%text);k=k+1;codes(k)=iachar(names(i)%text(j:j));end do
   k=k+1;codes(k)=0
  end do
  call emit('names',codes)
 end subroutine
 subroutine read_csc(a)
  type(csc_matrix),intent(out)::a
  integer::n,pointers
  read(u,*)a%n_rows,a%n_cols,n,pointers;allocate(a%indptr(pointers),a%indices(n),a%data(n))
  read(u,*)a%indptr;read(u,*)a%indices;read(u,*)a%data
 end subroutine
 subroutine emit_dense(name,a)
  character(*),intent(in)::name
  real(dp),intent(in)::a(:,:)
  call emit(name//'_shape',real(shape(a),dp));call emit(name//'_ptr',[real(dp)::]);call emit(name//'_idx',[real(dp)::])
  call emit(name//'_data',reshape(a,[size(a)]))
 end subroutine
 subroutine emit_csc(name,a)
  character(*),intent(in)::name
  type(csc_matrix),intent(in)::a
  call emit(name//'_shape',real([a%n_rows,a%n_cols],dp));call emit(name//'_ptr',real(a%indptr,dp))
  call emit(name//'_idx',real(a%indices,dp));call emit(name//'_data',a%data)
 end subroutine
 subroutine emit_csr(name,a)
  character(*),intent(in)::name
  type(csr_matrix),intent(in)::a
  call emit(name//'_shape',real([a%n_rows,a%n_cols],dp));call emit(name//'_ptr',real(a%indptr,dp))
  call emit(name//'_idx',real(a%indices,dp));call emit(name//'_data',a%data)
 end subroutine
 subroutine emit(name,a)
  character(*),intent(in)::name
  real(dp),intent(in)::a(:)
  write(v,*)name,size(a);write(v,'(*(es25.16e3,1x))')a
 end subroutine
end program
