program reference_dense_classification_scores_driver
 use sklearn_common,only:dp
 use sklearn_univariate_selection
 use sklearn_feature_selection,only:select_k_best
 use sklearn_csc,only:csc_matrix
 use sklearn_sparse,only:csr_matrix
 use sklearn_feature_extraction,only:feature_string
 implicit none
 class(generic_univariate_select),allocatable::model
 real(dp),allocatable::x(:,:),q(:,:),scores(:),pvalues(:),z(:,:),train(:,:),back(:,:)
 integer,allocatable::y(:),before(:),after(:)
 type(feature_string),allocatable::names(:)
 integer::u,v,kind,score,action,n,p,ny,nq,pq,i,ns
 real(dp)::control
 character(16)::scorer
 character(1024)::path
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 call get_command_argument(2,path);open(newunit=v,file=trim(path),status='replace')
 read(u,*)kind,score,action,control;read(u,*)n,p,ny;allocate(x(n,p),y(ny));read(u,*)y
 do i=1,n;read(u,*)x(i,:);end do
 read(u,*)nq,pq;allocate(q(nq,pq));do i=1,nq;read(u,*)q(i,:);end do
 select case(kind)
 case(0);allocate(select_percentile::model)
 case(1);allocate(select_fpr::model)
 case(2);allocate(select_fdr::model)
 case(3);allocate(select_fwe::model)
 case(4);allocate(generic_univariate_select::model)
 case(5);allocate(select_k_best::model)
 end select
 model%mode='k_best';model%percentile=control;model%alpha=control;model%param=control
 select type(model)
 type is(select_k_best);model%k=int(control)
 end select
 scorer='f_classif';if(score==1)scorer='chi2';model%score_func=scorer
 call random_seed(size=ns);allocate(before(ns),after(ns));call random_seed(get=before)
 write(v,*)'BEGIN',1
 if(action==2)then
  call univariate_classification_scores(x,y,scores,pvalues,scorer)
  call emit('scores',scores);call emit('pvalues',pvalues)
 else
  if(action==1)then;train=model%fit_transform(x,y)
  else;call model%fit(x,y)
  end if
  z=model%transform(q);call emit('scores',model%scores_);call emit('pvalues',model%pvalues_)
  call emit('metadata',real([model%n_features_in_],dp));call emit('support',merge(1._dp,0._dp,model%get_support()))
  call emit('indices',real(model%get_support_indices(),dp));names=model%get_feature_names_out();call emit_names(names)
  if(action==1)call emit_dense('train',train)
  call emit_dense('result',z)
  if(any(model%get_support()))then;back=model%inverse_transform(z);call emit_dense('inverse',back);end if
 end if
 call emit('input',reshape(x,[size(x)]));call emit('query',reshape(q,[size(q)]))
 call random_seed(get=after);call emit('preserved',real([merge(1,0,all(before==after))],dp));write(v,*)'END',1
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
